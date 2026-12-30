# Third-Party Notices

## Aurex

This project incorporates source code from **Aurex** (`third_party/aurex`):

- Upstream: https://github.com/Blackwood416/Aurex
- Pinned commit: `124311ddb4828cd18a779c41d11ca3675e4ea8b5`
- License: MIT License (`third_party/aurex/LICENSE`, also `licenses/Aurex-MIT.txt`)
- Copyright: `Copyright (c) 2026 Blackwood416`

Local modifications for XLUDA integration / compatibility:
- Added explicit `#include <sycl/ext/intel/experimental/grf_size_properties.hpp>` in `src/kernels/sdpa_bf16.cpp` for oneAPI 2026.1 compilation compatibility.
- Built as a separate static library (`aurex.lib`) with DG2 AOT flags and called only through its native Level Zero `aurex::detail::append_*_l0` emitters via XLUDA's Level Zero stream command-list recording.
