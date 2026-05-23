#!/usr/bin/env python3
"""Idempotent patch for TRELLIS.2's DINOv3 conditioner.

`trellis2/modules/image_feature_extractor.py` runs a manual DINOv3 forward and
iterates `self.model.layer`. transformers >= 5 nests the encoder layers under
`self.model.model.layer` (DINOv3ViTModel now wraps a DINOv3ViTEncoder as
`.model`); older versions exposed `.layer` directly. Without this patch the
conditioner raises `AttributeError: 'DINOv3ViTModel' object has no attribute
'layer'` in real mode.

Verified equivalent: with the fix, extract_features reproduces transformers'
own DINOv3 encoder forward pass bit-for-bit (max abs diff 0.0).

See OpenSpec change provision-trellis2-runtime, task 3.8. Safe to re-run.
"""
import io
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TARGET = os.path.join(REPO, 'trellis2', 'modules', 'image_feature_extractor.py')

OLD = (
    "        for i, layer_module in enumerate(self.model.layer):\n"
    "            hidden_states = layer_module(\n"
    "                hidden_states,\n"
    "                position_embeddings=position_embeddings,\n"
    "            )"
)

NEW = (
    "        # transformers >= 5 nests the DINOv3 encoder layers under `.model`\n"
    "        # (DINOv3ViTModel.model is a DINOv3ViTEncoder holding the ModuleList);\n"
    "        # older versions exposed `.layer` directly. Support both.\n"
    "        layers = self.model.layer if hasattr(self.model, 'layer') \\\n"
    "            else self.model.model.layer\n"
    "        for i, layer_module in enumerate(layers):\n"
    "            hidden_states = layer_module(\n"
    "                hidden_states,\n"
    "                position_embeddings=position_embeddings,\n"
    "            )"
)


def main():
    if not os.path.isfile(TARGET):
        print('patch_conditioner: ERROR -- not found: %s' % TARGET)
        return 1
    with io.open(TARGET, 'r', encoding='utf-8') as f:
        src = f.read()
    if 'self.model.model.layer' in src:
        print('patch_conditioner: already applied -- nothing to do')
        return 0
    if OLD not in src:
        print('patch_conditioner: ERROR -- expected layer loop not found; '
              'the repo file may have changed. Patch not applied.')
        return 1
    with io.open(TARGET, 'w', encoding='utf-8') as f:
        f.write(src.replace(OLD, NEW, 1))
    print('patch_conditioner: applied DINOv3 / transformers>=5 compat fix')
    return 0


if __name__ == '__main__':
    sys.exit(main())
