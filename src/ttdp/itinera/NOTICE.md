This directory contains code adapted from ITINERA:
https://github.com/YihongT/ITINERA

Original license: GPL-3.0 (see LICENSE_ITINERA).

Files originating from the upstream repo (with modifications):
- pipeline.py        ← model/itinera_en.py
- search.py          ← model/search.py
- spatial.py         ← model/spatial.py
- utils/funcs.py     ← model/utils/funcs.py
- utils/all_en_prompts.py  ← model/utils/all_en_prompts.py

Files preserved unchanged for reference:
- utils/_orig_proxy_call.py  ← model/utils/proxy_call.py
  (will be replaced by our OpenRouter wrapper in src/ttdp/llm/openrouter.py)
