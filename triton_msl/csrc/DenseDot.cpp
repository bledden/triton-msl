#include "DenseDot.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Parser/Parser.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "llvm/ADT/DenseSet.h"

using namespace mlir;

namespace {
bool hasShape(Value value, ArrayRef<int64_t> shape) {
  auto type = dyn_cast<RankedTensorType>(value.getType());
  return type && type.getShape() == shape;
}

bool isTileDimension(int64_t dim) { return dim == 16 || dim == 32; }

// Match backward from the sole store, recording precisely the SSA operations
// consumed. An unrelated load, barrier, helper, second store, etc. leaves an
// unmatched instruction and prevents selection.
class DenseDotMatcher {
  llvm::DenseSet<Operation *> matched;

  Operation *take(Value value, StringRef name, unsigned operands) {
    auto *op = value.getDefiningOp();
    if (!op || op->getName().getStringRef() != name ||
        op->getNumOperands() != operands || op->getNumResults() != 1 ||
        op->getNumRegions() || op->getNumSuccessors())
      return nullptr;
    matched.insert(op);
    return op;
  }

  bool axisRange(Value value, int axis, int length) {
    auto *expand = take(value, "tt.expand_dims", 1);
    if (!expand || cast<triton::ExpandDimsOp>(expand).getAxis() != axis)
      return false;
    auto *range = take(expand->getOperand(0), "tt.make_range", 0);
    if (!range)
      return false;
    auto r = cast<triton::MakeRangeOp>(range);
    return r.getStart() == 0 && r.getEnd() == length;
  }

  // base + row * cols + col. Check the axes, strides and argument role
  // individually. Equal sizes alone cannot distinguish a transposed matrix.
  bool rowMajor(Value value, Value base, int rows, int cols) {
    if (!hasShape(value, {rows, cols}))
      return false;
    auto *sum = take(value, "tt.addptr", 2);
    if (!sum)
      return false;
    auto *rowBroadcast = take(sum->getOperand(0), "tt.broadcast", 1);
    auto *colBroadcast = take(sum->getOperand(1), "tt.broadcast", 1);
    if (!rowBroadcast || !colBroadcast ||
        !hasShape(rowBroadcast->getOperand(0), {rows, 1}) ||
        !hasShape(colBroadcast->getOperand(0), {1, cols}) ||
        !axisRange(colBroadcast->getOperand(0), 0, cols))
      return false;
    auto *rowPtr = take(rowBroadcast->getOperand(0), "tt.addptr", 2);
    if (!rowPtr)
      return false;
    auto *splat = take(rowPtr->getOperand(0), "tt.splat", 1);
    auto *mul = take(rowPtr->getOperand(1), "arith.muli", 2);
    if (!splat || splat->getOperand(0) != base || !mul ||
        !axisRange(mul->getOperand(0), 1, rows))
      return false;
    auto *constant = take(mul->getOperand(1), "arith.constant", 0);
    if (!constant)
      return false;
    auto stride = constant->getAttrOfType<DenseIntElementsAttr>("value");
    return stride && stride.isSplat() && stride.getElementType().isInteger(32) &&
           stride.getSplatValue<APInt>().getSExtValue() == cols;
  }

  bool operand(Value tile, Value base, int rows, int cols, int role,
               Attribute resultEncoding) {
    auto type = cast<RankedTensorType>(tile.getType());
    auto layout = dyn_cast_or_null<triton::gpu::DotOperandEncodingAttr>(
        type.getEncoding());
    if (!layout || layout.getOpIdx() != role ||
        layout.getParent() != resultEncoding)
      return false;
    auto *localLoad = take(tile, "ttg.local_load", 1);
    if (!localLoad)
      return false;
    auto *alloc = take(localLoad->getOperand(0), "ttg.local_alloc", 1);
    if (!alloc || !alloc->getResult(0).hasOneUse())
      return false;
    auto mem = cast<triton::gpu::MemDescType>(alloc->getResult(0).getType());
    if (mem.getMutableMemory() || mem.getShape() != ArrayRef<int64_t>({rows, cols}) ||
        !isa<triton::gpu::SwizzledSharedEncodingAttr>(mem.getEncoding()))
      return false;
    auto *load = take(alloc->getOperand(0), "tt.load", 1);
    if (!load)
      return false;
    auto read = cast<triton::LoadOp>(load);
    return !read.getIsVolatile() && read.getCache() == triton::CacheModifier::NONE &&
           read.getEvict() == triton::EvictionPolicy::NORMAL &&
           rowMajor(read.getPtr(), base, rows, cols);
  }

public:
  std::optional<DenseDot> match(triton::FuncOp fn) {
    if (!fn.isPublic() || !llvm::hasSingleElement(fn.getBody()) ||
        fn.getFunctionType().getNumResults() || fn.getNumArguments() != 3)
      return {};
    Block &block = fn.getBody().front();
    for (auto arg : block.getArguments()) {
      auto ptr = dyn_cast<triton::PointerType>(arg.getType());
      if (!ptr || !ptr.getPointeeType().isF32() || ptr.getAddressSpace() != 1)
        return {};
    }
    if (!isa<triton::ReturnOp>(block.back()) || block.back().getNumOperands() ||
        block.getOperations().size() > 96)
      return {};
    // Requiring the store immediately before the return also fixes load/store
    // order. No operation outside the matched graph can execute in the kernel.
    Operation *storeOp = block.back().getPrevNode();
    auto store = dyn_cast_or_null<triton::StoreOp>(storeOp);
    if (!store || store->getNumOperands() != 2 || store->hasAttr("ignore_cta") ||
        store.getCache() != triton::CacheModifier::NONE ||
        store.getEvict() != triton::EvictionPolicy::NORMAL)
      return {};
    Value result = store.getValue();
    if (auto *convert = take(result, "ttg.convert_layout", 1))
      result = convert->getOperand(0);
    auto *dotOp = take(result, "tt.dot", 3);
    if (!dotOp)
      return {};
    auto dot = cast<triton::DotOp>(dotOp);
    if (dot.getInputPrecision() != triton::InputPrecision::IEEE ||
        dot.getMaxNumImpreciseAcc() != 0)
      return {};
    auto a = dyn_cast<RankedTensorType>(dot.getA().getType());
    auto b = dyn_cast<RankedTensorType>(dot.getB().getType());
    auto c = dyn_cast<RankedTensorType>(dot.getC().getType());
    if (!a || !b || !c || a.getRank() != 2 || b.getRank() != 2 ||
        !a.getElementType().isF32() || !b.getElementType().isF32() ||
        !c.getElementType().isF32() ||
        !isa_and_nonnull<triton::gpu::BlockedEncodingAttr>(c.getEncoding()))
      return {};
    auto m = a.getDimSize(0), k = a.getDimSize(1), n = b.getDimSize(1);
    if (!isTileDimension(m) || !isTileDimension(n) || !isTileDimension(k) ||
        b.getDimSize(0) != k || !hasShape(dot.getC(), {m, n}))
      return {};
    auto *zero = take(dot.getC(), "arith.constant", 0);
    if (!zero)
      return {};
    auto initial = zero->getAttrOfType<DenseFPElementsAttr>("value");
    if (!initial || !initial.isSplat() ||
        !initial.getSplatValue<APFloat>().isPosZero())
      return {};
    if (!operand(dot.getA(), block.getArgument(0), m, k, 0, c.getEncoding()) ||
        !operand(dot.getB(), block.getArgument(1), k, n, 1, c.getEncoding()) ||
        !rowMajor(store.getPtr(), block.getArgument(2), m, n) ||
        matched.size() + 2 != block.getOperations().size())
      return {};
    return DenseDot{int(m), int(n), int(k), fn.getSymName().str()};
  }
};
} // namespace

std::optional<DenseDot> recognizeDenseDot(const char *text) {
  MLIRContext ctx;
  ctx.loadDialect<triton::TritonDialect, triton::gpu::TritonGPUDialect,
                  arith::ArithDialect>();
  auto mod = parseSourceString<ModuleOp>(text, &ctx);
  if (!mod || !llvm::hasSingleElement(*mod->getBody()))
    return {};
  auto ctas = (*mod)->getAttrOfType<IntegerAttr>("ttg.num-ctas");
  auto fn = dyn_cast<triton::FuncOp>(mod->getBody()->front());
  if (!fn || !ctas || ctas.getInt() != 1)
    return {};
  return DenseDotMatcher().match(fn);
}
