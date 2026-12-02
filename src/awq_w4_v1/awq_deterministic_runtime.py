from __future__ import annotations

import functools


def configure_autoawq_deterministic_gemm() -> dict:
    """
    Freeze AutoAWQ WQLinear_GEMM inference to Triton SPLIT_K=1.

    Why:
      AutoAWQ 0.2.9 WQLinear_GEMM normally calls awq_gemm_triton
      with split_k_iters=8. The Triton kernel uses tl.atomic_add when
      SPLIT_K > 1, so repeated forwards can differ slightly from
      non-deterministic floating-point accumulation order.

    Scientific semantics:
      - quantized weights/scales/zeros unchanged
      - W4/G128/zero_point/GEMM unchanged
      - only inference reduction schedule is frozen
      - SPLIT_K=1 removes the atomic reduction path
    """
    import awq.modules.linear.gemm as gemm

    if getattr(gemm, "_pfq_deterministic_splitk1", False):
        return {
            "status": "ALREADY_PATCHED",
            "awq_ext": gemm.awq_ext is not None,
            "triton_available": bool(gemm.TRITON_AVAILABLE),
            "split_k_iters": 1,
        }

    # We explicitly freeze the runtime implementation used by this paper.
    # Do not silently switch to autoawq-kernels or naive fallback.
    if gemm.awq_ext is not None:
        raise RuntimeError(
            "Unexpected autoawq-kernels/awq_ext present; "
            "deterministic Triton SPLIT_K=1 contract would not apply"
        )

    if not gemm.TRITON_AVAILABLE:
        raise RuntimeError(
            "AutoAWQ Triton backend unavailable; "
            "deterministic SPLIT_K=1 contract cannot be enforced"
        )

    original = gemm.awq_gemm_triton

    @functools.wraps(original)
    def splitk1(*args, **kwargs):
        args = list(args)

        # Signature:
        # awq_gemm_triton(input, qweight, scales, qzeros,
        #                 split_k_iters, ...)
        if len(args) >= 5:
            args[4] = 1
            kwargs.pop("split_k_iters", None)
        else:
            kwargs["split_k_iters"] = 1

        return original(*args, **kwargs)

    gemm.awq_gemm_triton = splitk1
    gemm._pfq_deterministic_splitk1 = True
    gemm._pfq_original_awq_gemm_triton = original

    return {
        "status": "PATCHED",
        "awq_ext": False,
        "triton_available": True,
        "split_k_iters": 1,
    }
