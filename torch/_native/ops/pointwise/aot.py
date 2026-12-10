from __future__ import annotations

from functools import cache
from pathlib import Path
from typing import Any, cast, Literal, TYPE_CHECKING

from torchgen.native_aot_decl import load_by_path, NativeCoverage


if TYPE_CHECKING:
    from torchgen.model import FunctionSchema, NativeFunction


_CFG = load_by_path(
    "pointwise_aot_config", str(Path(__file__).parents[2] / "cutedsl/config.py")
)
_META = load_by_path(
    "pointwise_export_metadata", str(Path(__file__).with_name("export_metadata.py"))
)
_DTYPES = _CFG.POINTWISE_AOT_DTYPES
_UNSTRUCTURED = {"abs", "deg2rad", "rad2deg", "angle", "rsub.Tensor"}


@cache
def _schema(op: str) -> FunctionSchema:
    from tools.native_aot.gen_aot_lib import _native_function

    return cast("NativeFunction", _native_function(op, structured=False)).func


class Arithmetic(NativeCoverage):
    DISPATCH_KEY = "CUDA"
    KERNEL_MODULE = "aot_kernels.py"
    ARCHS = _CFG.pointwise_aot_archs()
    # Every launched tensor has the same positive shape, whose product is
    # checked by the matcher before deriving the ABI's 32-bit extents.
    CHECKS_INT32_SHAPES = True
    CPP_LAUNCH_TENSOR = "PointwiseAotTensorView"

    def __init__(self, op: str, nin: int) -> None:
        self.ATEN_OP: str = op
        self.nin: int = nin
        self.explicit_out = op.endswith(".out")
        self.STRUCTURED: bool = not self.explicit_out and op not in _UNSTRUCTURED
        self.EXACT: bool = op == "round"

    def _presets(self, dtype: str) -> tuple[tuple[int, int, int], ...]:
        bits = _DTYPES[dtype][1] * 8
        return _CFG.pointwise_presets(
            self.ATEN_OP, max(bits, 32), bits, self.nin, dtype=dtype
        )

    def kernel_precompile_grid(self) -> list[dict[str, Any]]:
        common: dict[str, Any] = {
            "op": self.ATEN_OP,
            "dtype": list(_DTYPES),
            "eligible": True,
        }
        grid: list[dict[str, Any]] = [
            dict(
                common,
                dtype=dtype,
                layout="dense",
                work_per_thread=work_per_thread,
                vec_bits=bits,
                transpose=0,
            )
            for dtype in _DTYPES
            for work_per_thread, bits in dict.fromkeys(
                (e, b) for _, e, b in self._presets(dtype)
            )
        ]
        if self.ATEN_OP != "rsub.Tensor":
            for shape in range(len(_CFG.POINTWISE_TMA_SHAPES) + 1):
                first = int(
                    shape > 0
                    and _CFG.POINTWISE_TMA_SHAPES[shape - 1][0]
                    * _CFG.POINTWISE_TMA_SHAPES[shape - 1][1]
                    < _CFG.POINTWISE_PADDED_TMA_MIN
                )
                grid.append(
                    dict(
                        common,
                        layout="tma",
                        work_per_thread=1,
                        vec_bits=128,
                        transpose=list(range(first, 1 << self.nin)),
                        shape=shape,
                    )
                )
        return grid

    def cpp_includes(self) -> str:
        return "#include <cmath>\n#include <initializer_list>\n#include <c10/core/impl/COW.h>"

    def cpp_helpers(self) -> str:
        shapes = "\n".join(
            f"  if (rows == {r} && cols == {c}) m.shape = {i + 1};"
            for i, (r, c) in enumerate(_CFG.POINTWISE_TMA_SHAPES)
        )
        return f"""
// The launcher consumes metadata already validated by the matcher. Creating
// an ATen view here would dispatch and validate the same metadata again.
struct PointwiseAotTensorView {{
  const void* data;
  int64_t sizes[3], strides[3];
  const void* const_data_ptr() const {{ return data; }}
  void* mutable_data_ptr() const {{ return const_cast<void*>(data); }}
  int64_t size(int i) const {{ return sizes[i]; }}
  int64_t stride(int i) const {{ return strides[i]; }}
}};
struct PointwiseAotMatch {{
  int layout=0, work_per_thread=1, vec_bits=128, transpose=0, shape=0;
  int64_t numel=0, rows=0, cols=0;
  at::ScalarType dtype=at::ScalarType::Undefined;
}};
struct PointwiseAotPreset {{ at::ScalarType dtype; int64_t min_n; int work_per_thread, vec_bits; }};
inline PointwiseAotMatch pointwise_aot_match(
    std::initializer_list<const at::Tensor*> ins, const at::Tensor* out,
    const cudaDeviceProp* props, std::initializer_list<PointwiseAotPreset> presets) {{
  const auto& ref = **ins.begin();
  PointwiseAotMatch m;
  if (!ref.is_cuda() || ref.layout() != at::kStrided ||
      ref.is_neg() || ref.is_conj() || ref._is_zerotensor()) return m;
  const auto n = m.numel = ref.numel();
  constexpr auto max_index = std::numeric_limits<int32_t>::max();
  if (n == 0 || n >= max_index) return m;
  const auto sizes = ref.sizes();
  const auto strides = ref.strides();
  const auto device = ref.device();
  const auto dtype = m.dtype = ref.scalar_type();
  if (out && (out->sizes() != sizes || out->scalar_type() != dtype ||
      out->device() != device || out->is_neg() || out->is_conj() || out->_is_zerotensor() ||
      c10::impl::cow::is_cow_data_ptr(out->storage().data_ptr()))) return m;
  const auto out_ptr = out ? out->const_data_ptr() : nullptr;
  if (reinterpret_cast<uintptr_t>(out_ptr) % 16) return m;
  bool dense = ref.is_non_overlapping_and_dense();
  if (out) dense = dense && out->strides() == strides;
  const auto ref_ptr = ref.const_data_ptr();
  bool aliases_output = false;
  bool first = true;
  for (const auto* t : ins) {{
    const bool is_ref = t->is_same(ref);
    if (!first && is_ref) continue;
    first = false;
    if (!is_ref && (t->layout() != at::kStrided || t->device() != device ||
        t->sizes() != sizes || t->scalar_type() != dtype ||
        t->is_neg() || t->is_conj() || t->_is_zerotensor())) return m;
    const auto ptr = is_ref ? ref_ptr : t->const_data_ptr();
    if (reinterpret_cast<uintptr_t>(ptr) % 16) return m;
    const auto input_strides = is_ref ? strides : t->strides();
    dense = dense && input_strides == strides;
    if (out && out->is_alias_of(*t)) {{
      aliases_output = true;
      if (!(out_ptr == ptr && out->strides() == input_strides) &&
          at::get_overlap_status(*out, *t) != at::MemOverlapStatus::No) return m;
    }}
  }}
  const auto width = ref.element_size();
  if (dense) {{
    const auto bits = width * 8;
    const double fill = props->multiProcessorCount * props->maxThreadsPerMultiProcessor / double({_CFG.POINTWISE_REFERENCE_LANES});
    for (const auto& p : presets) if (p.dtype == dtype && n >= p.min_n * fill) {{
      m.work_per_thread = p.work_per_thread; m.vec_bits = p.vec_bits;
    }}
    if (n % (m.vec_bits / bits) == 0) m.layout = 1;
    return m;
  }}
  if (aliases_output || sizes.size() != 2 || (out ? !out->is_contiguous() : strides[1] != 1)) return m;
  const auto rows = m.rows = sizes[0], cols = m.cols = sizes[1];
  if (rows % {_CFG.TMA_TILE} || cols % {_CFG.TMA_TILE}) return m;
{shapes}
  int index = 0, transposed = 0;
  for (const auto* t : ins) {{
    const auto s = t->strides();
    const bool trans = s[0] == 1 && s[1] >= rows;
    if (!trans && !(s[1] == 1 && s[0] >= cols)) return m;
    const auto pitch = trans ? s[1] : s[0];
    const auto major = trans ? cols : rows, minor = trans ? rows : cols;
    // Both dimensions are >= one tile. Bound the last logical element's
    // storage offset before multiplication, even for an extreme pitch.
    if (pitch > (max_index - minor) / (major - 1) || (pitch * width) % 16 ||
        (trans && reinterpret_cast<uintptr_t>(t->const_data_ptr()) % 128)) return m;
    if (trans) {{ m.transpose |= 1 << index; ++transposed; }}
    ++index;
  }}
  if (transposed == 0 && n < {_CFG.POINTWISE_PADDED_TMA_MIN}) return m;
  const bool rows_first = transposed > int(ins.size()) - transposed + 1;
  const auto groups = (cols + {_CFG.TMA_TILE * _CFG.TMA_STAGES - 1}) / {_CFG.TMA_TILE * _CFG.TMA_STAGES};
  if ((rows_first ? groups : rows / {_CFG.TMA_TILE}) > 65535) return m;
  const auto smem = ins.size() * ({_CFG.TMA_STAGES * _CFG.TMA_TILE**2} * width + {_CFG.TMA_SMEM_ALIGNMENT}) + {_CFG.TMA_STAGES * 8};
  if (smem <= props->sharedMemPerBlockOptin) m.layout = 2;
  return m;
}}
"""

    def _argument_names(self, kind: Literal["Tensor", "Scalar"]) -> list[str]:
        from torchgen.model import BaseTy, BaseType

        expected = BaseType(BaseTy[kind])
        return [
            arg.name
            for arg in _schema(self.ATEN_OP).arguments.flat_non_out
            if arg.type == expected
        ]

    def _match_call(self, out: str) -> str:
        inputs = ", ".join("&" + n for n in self._argument_names("Tensor"))
        presets = ", ".join(
            f"{{{ctype}, {n}, {e}, {b}}}"
            for dtype, (ctype, _) in _DTYPES.items()
            for n, e, b in self._presets(dtype)
        )
        return f"pointwise_aot_match({{{inputs}}}, {out}, _naot_props, {{{presets}}})"

    def _checks(self) -> str:
        name = self._argument_names("Tensor")[0]
        types = " || ".join(f"{name}.scalar_type() == {v}" for v, _ in _DTYPES.values())
        check = f"if (!({types})) return false;\n"
        for scalar in self._argument_names("Scalar"):
            check += f"if ({scalar}.isComplex()) return false;\nconst auto {scalar}_double = {scalar}.to<double>();\nif (!(std::abs({scalar}_double) <= std::numeric_limits<float>::max())) return false;\n"
            if self.ATEN_OP in ("add.Tensor", "sub.Tensor", "rsub.Tensor"):
                check += f"if ({scalar}.isBoolean()) return false;\n"
        return check

    def cpp_covers(self) -> str:
        out = "&out" if self.explicit_out else "nullptr"
        if self.STRUCTURED:
            out = "out ? &*out : nullptr"
        layouts = "== 1" if self.ATEN_OP == "rsub.Tensor" else "!= 0"
        return self._checks() + f"return {self._match_call(out)}.layout {layouts};"

    def cpp_dispatch_prelude(self) -> str:
        out = "&out" if self.STRUCTURED or self.explicit_out else "nullptr"
        return (
            self._checks()
            + f"const auto match = {self._match_call(out)};\nif (!match.layout) return false;"
        )

    def cpp_dispatch(self, spec: dict[str, Any]) -> str:
        dtype = f"match.dtype == {_DTYPES[spec['dtype']][0]}"
        layout = (
            f"match.layout == 1 && match.work_per_thread == {spec['work_per_thread']} && match.vec_bits == {spec['vec_bits']}"
            if spec["layout"] == "dense"
            else f"match.layout == 2 && match.transpose == {spec['transpose']} && match.shape == {spec['shape']}"
        )
        return dtype + " && " + layout

    def cpp_launch(self, spec: dict[str, Any], launch_fn: str) -> str:
        names = self._argument_names("Tensor")
        input_views = [f"input{k}" for k in range(len(names))]
        tensors = [*input_views, *([input_views[0]] * (3 - len(names))), "output_view"]
        if spec["layout"] == "dense":
            vector = spec["vec_bits"] // (_DTYPES[spec["dtype"]][1] * 8)
            view_metadata = f"{{match.numel / {vector}, {vector}}}, {{{vector}, 1}}"
            views = "".join(
                f"const PointwiseAotTensorView {view}{{{name}.const_data_ptr(), {view_metadata}}};\n"
                for view, name in zip(input_views, names, strict=True)
            )
            views += f"const PointwiseAotTensorView output_view{{out.mutable_data_ptr(), {view_metadata}}};\n"
        else:
            views = "".join(
                f"const PointwiseAotTensorView {view}{{{name}.const_data_ptr(), "
                f"{{match.rows, match.cols}}, {{{name}.stride(0), {name}.stride(1)}}}};\n"
                for view, name in zip(input_views, names, strict=True)
            )
            views += "const PointwiseAotTensorView output_view{out.mutable_data_ptr(), {1, match.rows, match.cols}, {match.numel, match.cols, 1}};\n"
        scalars = [f"{s}.to<float>()" for s in self._argument_names("Scalar")]
        scalars += ["1.0f"] * (1 - len(scalars))
        prelude = ""
        result = ""
        if not self.STRUCTURED and not self.explicit_out:
            native_order = (
                list(reversed(names)) if self.ATEN_OP == "rsub.Tensor" else names
            )
            inputs = "".join(f".add_const_input({n})" for n in native_order)
            prelude = f"at::Tensor out;\nauto iter = at::TensorIteratorConfig().add_output(out){inputs}.build();\nout = iter.output();\n"
            result = "\naot_result = out;"
        return (
            prelude
            + views
            + f"{launch_fn}({', '.join([*tensors, *scalars])}, at::cuda::getCurrentCUDAStream());"
            + result
        )


def declarations() -> list[Arithmetic]:
    copy = load_by_path(
        "pointwise_aot_copy", str(Path(__file__).with_name("aot_copy.py"))
    )
    return [
        Arithmetic(spec.name, spec.nin) for spec in _META.ARITHMETIC_SPECS if spec.aot
    ] + [copy.Copy()]
