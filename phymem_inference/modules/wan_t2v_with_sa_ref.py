#!/usr/bin/env python3
"""WanT2V patch for SA adapter reference tokens and masks."""

from __future__ import annotations

import types


def patch_want2v_for_sa_reference(model_t2v, reference_tokens, ref_attention_mask):
    model_t2v._reference_tokens = reference_tokens
    model_t2v._ref_attention_mask = ref_attention_mask

    if getattr(model_t2v, "_sa_ref_generate_patched", False):
        return model_t2v

    original_generate = model_t2v.generate

    def generate_with_sa_reference(self, *args, **kwargs):
        self.model._reference_tokens = getattr(self, "_reference_tokens", None)
        self.model._ref_attention_mask = getattr(self, "_ref_attention_mask", None)
        return original_generate(*args, **kwargs)

    model_t2v.generate = types.MethodType(generate_with_sa_reference, model_t2v)
    model_t2v._sa_ref_generate_patched = True
    return model_t2v
