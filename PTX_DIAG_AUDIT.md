# EXT-04 PTX 翻译器诊断改动审计报告

- 工作树：`G:\xluda-esimd\worktrees\EXT-04`（分支 `ext/ptx-diag`）
- 基线：`38832ee`（`feat: L0 pre-recorded graph replay, ...`）
- 目标文件：`src/ptx/ptx_to_ocl.cpp`（相对基线最终 `git diff --numstat` 为 `+407/-122`），测试位于 `tests/ptx_unit_tests/`，本报告位于 `PTX_DIAG_AUDIT.md`。
- 白名单合规：
  - 仅修改了跟踪文件 `src/ptx/ptx_to_ocl.cpp`；新增 `tests/ptx_unit_tests/` 下测试源码与本报告。
  - **未修改** `src/ptx/ocloc_compiler.cpp`、`src/ptx/fatbin_parser.cpp`、`src/nvcuda/`、`include/`、`src/common/`、任何现有测试文件、评分权重或安装目录。对这些文件的引用均为只读代码审查。
  - 未访问外部网络/API，未 push，编译产物与测试缓存全部限制在本 worktree `build/` 下，测试均设置隔离的 `CUDA_A770_CACHE_DIR` 且 `CUDA_A770_DUMP_KERNELS=0`。
  - `NOTES.md` 为接手前已存在的进度笔记（被 worktree gitdir 的 `info/exclude` 忽略），未修改、未提交；`build/` 不入库。

---

## 1. 前作者改动概览与逐类处置结论

前作者对 `src/ptx/ptx_to_ocl.cpp` 做了约 `+318/-103` 行修改，未做编译验证。其核心方向是：
1. 给 token / `Inst` 增加源字节偏移 `offset`，Parser 记录错误并用 `ptx_diagnostic` 生成带函数/kernel 名、行号、原因、opcode 和原始行摘录的错误字符串；
2. 把未知指令末尾的 `/* unsupported ptx op: ... */` 注释改为 `reject(...)`，`FuncContext` 记录 `failed_inst` / `failure_reason` 并停止发射，`ptx_translate_internal` 返回 `false` 且不填充部分 `out_ocl` / `out_kernels`；
3. 对 `mma`、`ldmatrix`、`cp.async`、`atom/red`、`cvt`、`setp`、`mul24`、`vote`、`redux`、`bar`、`fence` 等增加严格的指令形式与操作数校验；
4. 在 prelude 增加 `a770_lop3` 和 `a770_mul24` 两个 helper，并在 `kOclPreludeCommon` 增加一行 revision 注释。

接手后实测发现：前作者版本虽然可以用 MSVC 编译通过，但其规则**过度收紧**，在基线能处理的 498 个真实/测试 PTX 模块中有 **330 个被误拒**（误拒率 66.3%），包括大量 llama.cpp / ggml / CUB 实际使用的构造。本次审计在保留其正确核心与解析器修复的同时，修正了误伤并补齐了它遗漏/未接线的部分。

### 1.1 接受（保留）的前作者改动及原因

| 改动内容 | 当前位置（`src/ptx/ptx_to_ocl.cpp`） | 保留原因 / 验证依据 |
|---|---|---|
| 未知/不支持指令末尾改为 `reject("unsupported opcode or operand form")`，不再生成 `/* unsupported ptx op */` | `4256`；`emit_stmts` 遇 `failed_inst` 提前返回 `4259-4308` | 杜绝寄存器默认初始化为 0、结果静默错误的 OpenCL C 被编进二进制 |
| `ptx_diagnostic` 与 `Parser::fail`、`Token::offset`、`Inst::offset`、失败时不输出部分结果 | `1238`、`1558`、`1604-1630`、`4446-4472`、`4616-4619`、`4727-4732` | 错误信息含 kernel/func 名、行号、原因（含 `raw_opcode`）和原文行（最长 240 字符摘录）；`out_ocl` 与 `out_kernels` 仅在全成功时写出（`kernels` 局部暂存 `4588`、`4731-4732`） |
| `::` 数字缓存后缀拼接（`L2::128B` 被 lexer 拆成 `Int("128")` + `Ident("B")` 后按相邻 offset 拼回） | `2118-2135`（拼接判断 `2128`） | **关键解析修复**：基线把 `128B` 拆坏，导致整条 `cp.async...L2::128B` 被丢弃、后续 `%r` 操作数被误当 opcode。真实模块 `00072` 中 102 条 `cp.async` 在基线里生成 **0 次 `a770_cp_async` 调用 + 102 条 unsupported 注释**，修复后生成 **102 次 `a770_cp_async` 调用 + 0 条 unsupported 注释**（两者均 `rc=0`） |
| 十进制整数 token 补 `t.text.assign` | `1360`（删除了 `1368` 多余重复赋值） | 基线该分支从未给 `t.text` 赋值，`strtoll("")=0`，导致 `-1` 等负立即数在逗号/括号后变成 `0`；修复后 `mov.u32 %r1, -1` 生成 `0xffffffffu` |
| 解析器错误边界：缺 `;`、未闭合 `{}`/`func`、块嵌套 >128 深度保护、`parse_param` 循环进度保护、`[...]` 缺失 `]` 或非整数偏移、非 Ident token 操作数判 `Operand::Invalid`、畸形谓词报错 | `1888-1998`、`2001-2205`、`2255-2292` | 基线遇非 Ident token 直接 `next(); continue;` 跳过token，常把后续寄存器误作 opcode 并继续生成假成功 OCL；现在统一在翻译阶段明确失败。语法边界均用本机 `ptxas.exe` 核对（如 `[%rd1 + %r3]`、`ld.global.u32 {%r1}`、`ld.global.u32 _` 均被 `ptxas` 拒绝） |
| `PredPair`（含 `_` sink）解析与 `setp` 双谓词语义/别名修复 | `1875-1896`（`_` 仅在非 `|` 前缀时按 Discard）、`1947-1960`（`|` 后非 Ident 判 Invalid，本次加固）、`3553-3567` | `p\|q` 语义经 ZLUDA `emit_setp_bool_impl` 源码和 `setp_pred2` 参考向量核对：`p = cond BoolOp c`、`q = !cond BoolOp c`，先算入临时变量 `_sp_p`/`_sp_q` 再写回避免 `c` 与目的寄存器别名覆盖；支持 `_` 丢弃其中一个目的 |
| `mma` 严格限定 5 种已实现 helper 形式 + 精确向量长度 | `4192-4254` | 5 种形式为 `m16n8k16` `f32.f16.f16.f32`、`f16.f16.f16.f16`、`f32.bf16.bf16.f32`、`s32.s8.s8.s32` 与 `m16n8k32` `s32.s8.s8.s32`；逐个核对 prelude helper 参数个数一致。基线会把 TF32 `m16n8k8` 或不匹配形状落到 f16 分支计算（用户背景点名的危险路径），现在明确拒绝 |
| `cp.async` 修饰符/操作数校验与同步近似、`commit/wait` 免 CTA barrier、支持 `src-size` 或 `ignore-src` 谓词（含 `!`）及 `L2::cache_hint` 策略参数 | `2975-3004` | 拒绝 `bulk`/`mbarrier` 等异步/块拷贝修饰符；`ptxas` 证实 `.ca`/`.cg` 必需、4 个数据操作数之外不能再混加参数；`a770_cp_async` 按 `min(src_size, cp_size)` 拷贝并对剩余字节清零，语义匹配 |
| `mul24`/`mad24` 独立精确实现（`a770_mul24`） | prelude `458-470`，发射分支 `3618-3635` | 基线把 `mul24` 当 32 位 `mul`、把 `mad24` 当 `mad`。`mul24.hi` 取 64 位积 bits 47..16（右移 16），24 位有符号截断符号扩展均用 ZLUDA 4 组参考向量验证完全一致；`ptxas` 证实 `mul24` 必须带 `.lo/.hi`、`mul24.sat` 与 `mad24.lo.sat` 非法（与代码限制一致） |
| `cvt` 必须恰好 2 个类型修饰符 | `3332-3334` | 拒绝基线用错默认类型的形式（FP8 `e4m3x2`/`e5m2x2` 不在 `is_ptx_type_mod` 内，以及多类型的 `cvt.pack`） |
| `setp`/`set` 显式比较符、`BoolOp` 对应操作数个数 | `3481`、`3545-3546` | 基线未知比较符默认 `eq`，现在 `cmp_op` 为空即拒绝 |
| `atom`/`red` 显式 `aop`（拒绝未知原子操作被当 `add`）、类型/原子性白名单、精确操作数个数、`f16` 仅 `add`、`f64`/`f32.cas`/向量原子明确拒绝、`res` 为空拒绝 | `4011-4088`；`red` `cas` 拒绝 | 基线对未知 `aop` 默认 `add`（危险！）、`atom.f64.add` 用整数 `atom_add` 加浮点位模式、`atom.cas.f32` 静默写回 `0`；这些现在都在翻译期失败。支持 sink `_` 目的（`ptxas` 允许 `atom... _,`），`L2::cache_hint` 策略操作数计入个数校验后被忽略 |
| `vote`/`redux` 未知操作拒绝 | `4125`（`vote`）、`4145`（`redux`） | 基线未知 `redux` 操作默认按 `add` 累加，未知 `vote` 静默不写目的寄存器 |
| `cvta` 拒绝 `shared::cluster` | `3133` | 分布式共享内存 cluster 地址映射未实现 |

### 1.2 前作者遗漏、本次补齐或增强的改动

| 改动 | 位置 | 说明 |
|---|---|---|
| 将 `a770_lop3` 真正接入 `lop3.b32` 发射 | `3824-3833`（helper 在 `448-455`） | 前作者写了 `a770_lop3` helper 却**没有在 `emit_inst` 调用它**，导致常见 `lop3.b32` 落入未知指令被拒（基线则只是注释掉）。现在检查 `raw_opcode == "lop3.b32"`、`ops.size()==5`、`ops[4]` 为 `ImmInt`，生成 `a770_lop3(a, b, c, lut&0xFF)` 调用 |
| `nop` 加入兼容空操作 | `2905-2909` | `nop;` 是常见合法 PTX，基线生成注释无副作用，前作者却将其拒绝；现在精确映射为无操作（不生成 `unsupported ptx op` 文本） |
| 非 `%` 前缀的寄存器名地址解析：`is_mem_reg_base` 并用于 `resolve_mem_ptr`、`ld` 符号检查、`ld.param` 地址分支、`const` 向量分支 | `2738-2745`（helper），调用点 `2751/2783/2797/2810`、`3035-3039`、`3196`、`3233` | PTX 寄存器标识符允许不带 `%`（如 `.reg .u64 in_addr; ... ld.u32 %r1, [in_addr];`），真实 inline PTX 和测试都大量存在。基线 `resolve_mem_ptr` 只认 `%` 前缀，对 `[in_addr]` **静默返回 `(uintptr_t)(0 + off)` 空指针解引用**；前作者则误报 `unresolved memory symbol`。现在既不再误拒，又真正生成 `(uintptr_t)(in_addr)` 指针解引用 |
| `@` / `@!` 谓词名允许任意非空 `Ident`（不再强制 `%` 开头） | `2109` | 前作者要求 `front() == '%'`，误伤内联汇编常见的 `.reg .pred p; @p ...`、`@!in_range`（真实 ggml/cub PTX 中多次出现）；`open_pred` 通过 `lookup_reg` 查作用域内 `.pred` 寄存器，不依赖 `%` |
| 支持无空格指令写法 `.param.<type>` 与 `.reg.<type>` | `parse_param` `1753-1792`、`parse_block_body` `.reg` `2024-2025` 及 `.param` 分支 | 前作者和基线都只匹配 token `".param"`，而词法器把 `.param.u64` 作为单个 `Ident`。真实测试（如 ZLUDA `call.ptx`）中 `.param.u64 incr_out;` 被当未知 directive 跳过，基线随后把 `ld.param` 静默写成 `0`，前作者误报 unresolved。现在正确解析进参数/`local_vars` 表 |

### 1.3 收敛 / 回退（纠正前作者过度收紧导致误伤）的改动

| 指令/构造 | 前作者行为 | 本次收敛后行为与位置 | 原因与证据 |
|---|---|---|---|
| `trap` | 从 hint 中移除并落入拒绝 | 恢复兼容：`open_pred` + `return;`（非 `entry` 且有返回参数时 `return _ret_val;`）`2910-2915` | `trap` 在测试台缓存的真实 llama.cpp / ggml 模块中出现 70+ 次（`assert`/`__trap()`/`vprintf` 包装函数的不可达或冷分支）。基线 `return;` 近似不丢正常路径计算；同时修复基线在 non-void `.func` 里生成裸 `return;` 导致 ocloc 报错的隐患（改为 `return _ret_val;`，实测 `ocloc` 编译通过） |
| `discard`、`brkpt` | 改为拒绝 | 恢复基线兼容：与 `prefetch`、`prefetchu`、`createpolicy`、`pmevent`、`nanosleep` 一并作为良性 hint 空操作（`2905-2909`） | 延续基线对 hint/调试指令的容错，避免整模块因无关提示指令被拒；`createpolicy` 的值仅在带 `cache_hint` 的指令里作为被忽略的策略参数出现 |
| `bar`/`barrier` | 只接受 `bar.sync` 单个立即数且 `<16`、`bar.warp.sync` 单个 `0xFFFFFFFF` | 允许 `bar.sync`/`bar.cta.sync`/`barrier.sync`/`barrier.sync.aligned`/`barrier.cta.sync`/`barrier.cta.sync.aligned` 带 1~2 个立即数或寄存器参数；允许 `bar.warp.sync`/`barrier.warp.sync` 带 1 个立即数或寄存器 mask，沿用基线同步映射（CTA `barrier` 或 `a770_bar_warp_sync`）`2934-2957`。仍拒绝 `bar.arrive`/`barrier.arrive`/`bar.red*` 及其他非法形式 | 前作者拒绝真实存在的 `bar.warp.sync -1`（nvcc 对 `__syncwarp()` 的常见输出，语料中大量命中）、`bar.warp.sync %r`、部分 mask 及 `bar.sync 0, 32`。仍拒绝 `bar.red` 是刻意的：基线只生成 `barrier()` 而不计算谓词归约结果（CUB radix sort/topk 中 `bar.red` 若继续会算错），显式失败优于假数据 |
| `membar`/`fence` | 仅允许 `membar.cta/gl` 和 `fence.acq_rel/sc.{cta,gpu}` | 增加 `membar.sys` 与 `fence.{acq_rel,sc}.sys`（`2958-2973`）；scope `cta` 映射 `memory_scope_work_group`，其余映射 `memory_scope_device`；`acq_rel` 用 `memory_order_acq_rel`，`sc`/`membar` 用 `memory_order_seq_cst`。继续拒绝 `fence.proxy*`、未知 fence 修饰符 | 真实 ggml kernel `ggml_cuda_ar_kernel` 用 `membar.sys`（`__threadfence_system()`）；`ptxas` 证实 `membar.sys`、`fence.acq_rel.sys`、`fence.sc.sys` 合法。所有通过形式均已用真实 `ocloc` 在 `dg2` 上编译验证 `memory_order_seq_cst` 合法 |
| `ld`/`st`/`atom`/`red` 内存序与作用域修饰符 | 直接拒绝 `acquire/release/acq_rel/relaxed/sc/cta/gpu/sys/mmio` | 允许常规顺序/作用域修饰符（`3006-3041` 预检不再拒绝；`atom` 修饰符白名单加入 `is_mem_order_or_scope_mod` `4024-4027`）；映射到基线的普通 load/store 与 device-scope 原子操作；`.mmio` 在非原子上等价 `volatile`（`3151`、`3257`）。继续拒绝 `cluster` scope、`shared::cluster` 地址空间 | `ld.relaxed.gpu`、`atom.relaxed.gpu`、`ld.acquire.gpu`、`atom.acq_rel.gpu` 是 libcu++/CUB/PyTorch 现代原子代码的常规形式（本机 CCCL 头文件数千处），基线本来就是忽略这些修饰符按普通原子/访存处理。`cluster`/`shared::cluster` 涉及线程块集群 DSMEM 语义，继续显式失败 |
| `ld`/`st` 宽度与操作数检查 | 拒绝 `v8`、`b128`、`(atomic && v2/v4)`，向量元组检查 | `find_vec_count` 增加 `v8`（`2858`），预检 `3006-3041` 支持 `.v8` 且要求 `Vec` 元组项数严格等于 2/4/8（并拒绝未知 `.vN` 如 `v16`、`b128`、向量原子、`ld` sink 目的）；`cache_policy` 额外操作数按精确个数 `3` 匹配 | `.v8.u8` 经 `ptxas` 验证合法（ISA 8.5+），基线 `ld`/`st` 循环本来就按 `vec_items` 个数逐项读写，支持 `v8` 零额外复杂度；未知 `.v16` 等仍明确拒绝。cache policy 存在时精确匹配 3 个操作数，防止无 hint 的多余操作数被静默忽略 |
| `ldmatrix` | 用 `raw_opcode` 字符串严格相等（单一修饰符顺序） | 改为修饰符集合白名单 + 恰好一个 `x1/x2/x4` + `sync/aligned/m8n8/b16` 必需 + 目的元组数精确等于矩阵数 `4151-4168` | `ptxas` 允许合法修饰符顺序变化（语料中有 `ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16`）；同时保留对生产缓存中常见的省略 `.shared`（`.b16`）和 `.shared::cta` 形式的支持（两者合计在缓存中出现数百次）。错误形状/类型/元组数仍显式拒绝 |

### 1.4 刻意保持显式失败的指令类别（即使基线返回 `rc=0`）

以下指令在基线里并非“兼容”，而是静默产生错值或丢掉操作，因此维持明确拒绝（均输出含 kernel/func 名、`line N`、原因/`raw_opcode`、原文行的错误）：

1. 未知 `base_op`、拼错的指令、未实现的 Hopper/Blackwell 指令族（`wgmma`、`tcgen05.*`、`mbarrier.*`、`tensormap.*`、`multimem.*` 等）。
2. `mma` 的 TF32（`m16n8k8`/`m16n8k4`）及任何非上述 5 种变体的形状、类型、行列布局或目的/源元组大小不符；`ldmatrix` 非 `m8n8`/`b16`/`x1~x4` 形状或元组不匹配。
3. `movmatrix`（基线只写注释、目的寄存器保留旧值）、`match.any`（基线只写注释）、`bmsk`、`vshr` 等基线未实现的计算指令。
4. TMA / bulk 拷贝与基于 mbarrier 的异步完成：`cp.async.bulk*`、`cp.reduce.async.bulk*`、`cp.async.bulk.commit_group`/`wait_group`、`cp.async.mbarrier.arrive`（基线会把 bulk 当同步 `a770_cp_async` 拿错第 4 参数，或对 bulk reduce/mbarrier 直接跳过）。`cp.async` 缺 `.ca/.cg` 或参数数目不合法也拒绝。
5. `bar.arrive`/`barrier.arrive`/`bar.red.*`（非阻塞到达和谓词归约不能被普通阻塞 barrier 替代）。
6. `fence.proxy*`（TMA/张量描述符 proxy fence）、`fence.sc.cluster`、未知 `membar` level。
7. cluster 相关地址空间/作用域：`shared::cluster`（含 `cvta` cluster 地址转换）与 `.cluster` 内存 scope。
8. 未实现的 `atom`/`red` 变体：`f64` 原子（基线用整数位模式做加法）、`f32 cas`、`f16` 非 `add` 原子、`f32` 不支持的操作（如 `sub`）、向量原子、操作数个数不对、未知名操作。
9. 不支持的转换类型（FP8 `e4m3x2`/`e5m2x2`、`cvt.pack` 多源打包）。
10. 未知比较符 `setp.bogus`、未知 `vote`/`redux` 操作、非法 `mul24`/`mad24` 形式（如无 `.lo/.hi`）、寄存器间接跳转 `bra %rd`（基线生成非法 C `goto`）。
11. 畸形语法与未解析符号/参数：缺 `;`、未闭合块/函数、`[` 未闭合、谓词对 `|` 后跟非标识符、无 `%` 也无声明的未定义符号 `[missing_sym]`、未定义的参数 `[missing]`、非法嵌套深度 >128。

---

## 2. 错误处理与上层 ABI 兼容性

### 2.1 调用链与返回值约定（只读核对源码）

`ptx_translate_internal` 返回 `false` 时：
- `out_ocl` 为空、`out_kernels` 为空、`out_err` 非空（`src/ptx/ptx_to_ocl.cpp:4446-4452` 开头清空，末尾成功才写入 `ocl.str()` 与 `kernels`）。

上层 `src/ptx/ocloc_compiler.cpp`（未修改）的处理完全兼容：
- `a770_ptx_translate_to_ocl`（`ocloc_compiler.cpp:1596-1632`）：
  - 入口先置 `*out_ocl = nullptr, *out_ocl_len = 0`（`1605-1606`）；`ptx_translate_internal` 失败时写 `err_buf` 并返回 **`-1`**（`1616-1619`）。
  - 测试中验证失败返回 `rc=-1`、`out` 指针为 `NULL`、`size` 为 `0`、`err_buf` 非空。
- `a770_ptx_compile_image`（`ocloc_compiler.cpp:1422-1594`）：
  - 入口置 `*out_mod = nullptr`（`1436`）；翻译失败发生在 `compile_ocl_in_process`（`1565`）**之前**（`1546`），写 `"PTX translation failed: %s"` 到 `err_buf` 并返回 **`-4`**（`1550-1551`）。
- `a770_ptx_compile_single_entry`（`ocloc_compiler.cpp:1739-1862`）：
  - 入口置 `*out_mod = nullptr`（`1753`）；先做 `slice_ptx_single_entry_ex`（只保留目标 `.entry` 与传递可达 `.func` 及引用全局量），再于 `1816` 调 `ptx_translate_internal`，失败时写 `"PTX single-entry translation failed for '<entry>': %s"` 并返回 **`-4`**，`1833` 的 ocloc 编译根本不会执行。
- 驱动侧消费者 `src/nvcuda/nvcuda.cpp`（未修改，只读核对）：
  - 模块整体加载 `nvcuda.cpp:1000-1004`：`a770_ptx_compile_image` 返回非 0 时记录 `A770_WARN`（含 `err_buf`）并返回 `CUDA_ERROR_NO_BINARY_FOR_GPU`。
  - lazy 单 kernel 编译 `nvcuda.cpp:3833-3841`（`ensure_lazy_func_compiled`）：`a770_ptx_compile_single_entry` 返回非 0 时记录 `A770_WARN`（含 `err_buf`）并返回 `CUDA_ERROR_INVALID_PTX`，`sub_ptx_mod` 保持 `nullptr`，不会用半截二进制建 module。
  - 结论：两个入口共享 `ptx_translate_internal`，`rc=-1`（translate）与 `rc=-4`（compile 前置翻译拒绝）都是既有契约内返回值，`err_buf` 契约与 `nvcuda` 错误码映射均兼容。

### 2.2 整模块拒绝 vs 逐 entry 隔离的边界

- **整模块编译 `a770_ptx_compile_image`**：按需求对危险/未知计算指令不再容错跳过，只要模块内任一待编译 entry（含其内联发射的 `.func`）包含不支持指令，就在调用 ocloc 前整模块失败（`rc=-4`）。这避免了把悄悄缺了矩阵/拷贝运算的模块放进 GPU 执行。
- **单 entry 编译 `a770_ptx_compile_single_entry`（上层 lazy kernel 加载路径）**：先经 `slice_ptx_single_entry` 剔除无关 `.entry`，因此无关 kernel 里的不支持指令**不会**拖垮正常 kernel。
- 良性 hint、缓存/内存序修饰符、`trap` 冷分支、`bar.warp.sync` 常见形式均已保持兼容，所以普通模块不会因为一条 hint 或冷路径 `trap` 触发整模块拒绝。
- 实测验证：
  - 合成双 entry 模块 `good() { ret; }` + `bad() { foobar.bogus; ret; }`：`compile_single_entry(good)` 用真实 ocloc 编译成功（`rc=0`、二进制非空、缓存第二次命中）；`compile_single_entry(bad)` 与 `compile_image(module)` 都返回 `-4` 且错误信息含 `kernel 'bad'`、行号、`foobar.bogus`。
  - 真实 ggml 模块（语料 `00204`，含 48 个 `.entry`）：16 个使用 TF32 `m16n8k8` 的 `float` kernel 单独切片翻译均被拒（`rc=-1`），同模块 **32 个 `__half` / `__nv_bfloat16` kernel** 单独切片翻译 **全部成功**（`rc=0`）。
  - 可达 `.func` helper 含 `wgmma` 时：`compile_single_entry(caller)` 返回 `-4`，错误含 `"for 'caller'"` 与 `"function 'broken', line ..."` 及原指令文本；同模块不含该调用链的 `other_ok` 编译成功。

---

## 3. 缓存 schema / 指纹说明与给主控集成者的提醒

### 3.1 本次修改已自动使磁盘缓存 key 改变（已实测）

- `src/ptx/ptx_to_ocl.cpp:27` 的 `kOclPreludeCommon` 内含一行唯一 revision 注释：
  `/* Translator revision: EXT-04 audited ptx diagnostics (fail unsupported compute/copy ops, keep benign hints). */`
- `ocloc_compiler.cpp:1376-1407` 的 `compute_build_translator_fingerprint()` 将 `kCanonicalMiniPtx` 经 `ptx_translate_internal` 翻译得到的 `probe_ocl`（无条件包含完整 prelude）做 FNV-1a 与字节 SHA-256 混合进 `build_fp`，再被 `a770_ptx_v3`（整模块，`ocloc_compiler.cpp:1464-1466`）与 `a770_ptx_single_v3`（单 entry，`ocloc_compiler.cpp:1784-1786`）两个缓存 key 哈希包含。
- **实测结果（在最终编译出的 DLL 上）**：
  1. `kCanonicalMiniPtx` 在基线 DLL 与最终 DLL 上翻译均 `rc=0`（若 probe 翻译失败会退化为只哈希固定 tag，本测试已验证 probe 成功，测试套件中也有 `test_fingerprint_canonical_probe_translates` 长期守护）；两者 `probe_ocl` **不相等**（`probe_ocl` 字节比较为 `False`）。
  2. 共享同一个全新 `CUDA_A770_CACHE_DIR`：基线 DLL 先编译写入 1 个 `.a770bin`（首次 `was_cache_hit=0`）；随后最终 DLL 在**同一目录**编译同一 PTX，`was_cache_hit=0`（**未命中基线旧缓存**），目录内 `.a770bin` 文件数从 1 变为 2；最终 DLL 第二次编译该 PTX `was_cache_hit=1`（命中自己的新 key）。返回码均为 `0`。

### 3.2 给主控集成者的缓存 schema 注意事项

1. **当前自动失效依赖 prelude revision 字符串与 probe 成功**：本 PR 未改 `ocloc_compiler.cpp`，schema tag 字面量仍是 `ocloc_translator_schema:v4`、`a770_ptx_v3`、`a770_ptx_single_v3`，但因为 prelude 文本变化，实际 `build_fp` 已变，旧基线磁盘缓存不会误命中。
2. **建议主控合并时顺手 bump schema tag（可选但推荐）**：如果合并冲突解决时丢掉了 `ptx_to_ocl.cpp:27` 的 revision 注释、或后续提交只改 C++ 分支而 prelude 完全不变，旧缓存就不会自动失效。由于 EXT-04 白名单禁止改 `ocloc_compiler.cpp`，请主控在合并时把 `ocloc_compiler.cpp:1381` 的 `ocloc_translator_schema:v4`（以及可选的 `a770_ptx_v3`/`a770_ptx_single_v3` tag）统一 bump 一个版本，形成不依赖注释文本的双保险。
3. **发现并定位一个基线已有 bug（不在 EXT-04 白名单，未修改，请主控修复）**：
   - `include/cuda_a770/a770_log.h:19-24` 的 `a770::env_str` 返回的是**单个共享的 `thread_local char buf[512]`** 指针。
   - `ocloc_compiler.cpp` 的 `a770_ptx_compile_single_entry` 在 `1777` 先取 `const char* salt = a770::env_str("CUDA_A770_CACHE_SALT", "")`，随后在 `1779` 调用 `get_cache_dir()`；`get_cache_dir()`（`172`）内部再次调用 `env_str("CUDA_A770_CACHE_DIR", ...)` **覆盖了同一块 `buf`**。因此 `1777` 的 `salt` 指针在 `1787` 参与哈希时指向的是**缓存目录路径字符串**，而不是 `CUDA_A770_CACHE_SALT` 的值。
   - 后果：在 `a770_ptx_compile_single_entry` 中，`CUDA_A770_CACHE_SALT` 实际不起作用（单测已实测：只改 salt 而缓存目录不变时，第二次编译仍然 `was_cache_hit=1` 命中）。相比之下 `compile_image`（`1455` 先取 `cache_dir`、`1462` 后取 `salt`、紧接着 `1467` 哈希）碰巧不受影响。
   - 建议主控修复方式（任选其一）：把 `1777` 改为 `const std::string salt_str = a770::env_str(...)` 并用 `salt_str` 哈希（在 `get_cache_dir()` 前拷贝）；或把 `env_str` 改为返回 `std::string`。
   - 本测试套件因此使用**每次测试独立的真实 `CUDA_A770_CACHE_DIR` 目录**（`get_cache_dir()` 每次调用实时读取环境变量、非静态缓存，已验证可靠隔离）做缓存隔离，而不依赖 `CUDA_A770_CACHE_SALT`。
4. **`%dynamic_smem_size` 仍为 `0u` 的原因说明（未在翻译器内强行改 ABI）**：
   - 动态 shared memory 的传递方式是给 `__kernel` 额外追加一个隐藏指针参数 `__local uchar* __a770_dyn_smem`（`ptx_to_ocl.cpp:4577-4580` 附近），由 `l0_runtime.cpp:3266-3269` 用 `zeKernelSetArgumentValue(kernel, num_args, shared_mem_bytes, nullptr)` 设置 SLM 参数。
   - 运行时只传了本地内存指针、**没有传大小整数值参数**，OpenCL C 2.0 也没有从 `__local` 指针反查分配字节数的内建函数。若只在 `ptx_to_ocl.cpp` 里多声明一个参数来接收大小，会和 `l0_runtime.cpp`/`nvcuda.cpp` 只设置 `num_args` 个参数及原 ABI 槽位错位，直接破坏所有使用动态 shared memory 的 kernel 启动。因此保持基线 `0u` 值（`special_reg_expr`），避免误伤正常读取 `%dynamic_smem_size` 的 kernel；若未来要精确支持，需在 `l0_runtime.cpp` 与 `nvcuda.cpp` 协同扩展隐藏参数 ABI（均不在本任务白名单内）。

---

## 4. 编译方式与产物

使用 MSVC `cl`（与 `scripts\build_all.bat` `:step2` 一致并附带 CMake 同款的 `/D_CRT_SECURE_NO_WARNINGS`、`/utf-8`），分别用纯 `vcvars64` 和官方 `scripts\with_oneapi.bat` 环境各编译验证过一次，输出统一在 worktree `build/`：

- 官方包装环境调用（`build/scratch/build_with_oneapi.bat`，验证后临时脚本已清理，命令如下）：
  `call scripts\with_oneapi.bat cl /nologo /O2 /std:c++20 /EHsc /MD /DWIN32_LEAN_AND_MEAN /DNOMINMAX /D_CRT_SECURE_NO_WARNINGS /utf-8 /I"<worktree>\include" /I"C:\Program Files\LevelZeroSDK\1.33.1\include" /DA770_PTX_EXPORTS /LD src\ptx\fatbin_parser.cpp src\ptx\ptx_to_ocl.cpp src\ptx\ocloc_compiler.cpp /Fo:"<worktree>\build\obj_ptx_oneapi\\" /Fe:"<worktree>\build\bin\Release\cuda_a770_ptx.dll" /link /IMPLIB:"<worktree>\build\obj_ptx_oneapi\cuda_a770_ptx.lib"`
- 编译结果：`exit=0`，**0 warning / 0 error**，生成 `build/bin/Release/cuda_a770_ptx.dll`（573,952 字节），由 `A770_PTX_EXPORTS` 导出 ABI（与 `build_all.bat` step2 相同，无需 `.def`）。
- `ocloc64.dll` 加载：`ocloc_compiler.cpp:449` 直接候选 `C:\Program Files (x86)\Intel\oneAPI\ocloc\latest\bin\ocloc64.dll`（本机存在），所有端到端编译测试均为**真实调用 in-process `ocloc` 编译 `dg2` native binary**（非 mock）。ocloc 是 CPU 编译器，本任务仅编译不上卡执行，未使用 `gpu_lock.py`，也未写安装目录与外部缓存。

---

## 5. 测试覆盖与实测结果

### 5.1 测试文件（均在 `tests/ptx_unit_tests/`，全部新增/更新于本任务白名单目录）

- `ptx_test_common.py`：`ctypes` 加载本 worktree `build/bin/Release/cuda_a770_ptx.dll`（可用环境变量 `CUDA_A770_PTX_DLL` 覆盖），精确绑定 `a770_ptx_translate_to_ocl`、`a770_ptx_slice_single_entry`、`a770_fatbin_extract_ptx`、`a770_ptx_count_entries`、`a770_ptx_compile_single_entry`、`a770_ptx_compile_image`、`a770_compiled_get_binary`、`a770_compiled_get_ocl_source`、`a770_compiled_was_cache_hit` 等导出。模块 import 时立即在 `build/` 下 `mkdtemp` 创建**全新空目录**赋给 `CUDA_A770_CACHE_DIR`，设置 `CUDA_A770_DUMP_KERNELS=0`，进程退出 `atexit` 清理；`isolated_cache_dir` 为需精确统计缓存文件的用例提供独立空目录上下文。所有 buffer 调用检查失败时指针/长度为 0、成功时 buffer 非空并用 `a770_ptx_free_buffer` 释放，`mod` 句柄用 `a770_compiled_destroy` 释放。
- `test_ptx_compat.py`：**288 个测试**。
  - `test_compat_*` **244 个**（远超 ≥50 要求）：覆盖整数 `add/sub/mul/mad` 各宽度、`.cc/.hi/.wide`、已修复语义的 `mul24/mad24`（含 `hi.sat.s32`）、`lop3.b32`、`dp4a/dp2a/prmt/sad/bfe/bfi/shf`；FP32 算术与超越函数、`fma`/`mad`/`sat`/`ftz`；FP64 df64 仿真与 `fp64_mode=1` 快速模式；FP16/BF16/`f16x2`/`bf16x2` 算术与 `cvt` 打包/转换；`ld/st` 标量与 `.v2/.v4/.v8` 向量、`.nc`、`.volatile`、`.mmio`（断言含 `volatile`）、`L1::`/`L2::` 缓存提示和 `L2::cache_hint` 策略参数；`ld.acquire/relaxed`、`st.release/relaxed` 内存序兼容；30 余种常见 `atom`/`red`（整数/f32/f16/cas/min/max/inc/dec/位操作/sink `_`/cache_hint/relaxed/acq_rel）；`cp.async` 各形式与谓词零填充；`shfl` 4 模式、`vote` 4 模式、`redux` 6 模式、`activemask`；`bar.sync`（含数量/寄存器）、`bar.warp.sync`（含 `-1`/寄存器/部分 mask）、`membar.cta/gl/sys`、`fence`；特殊寄存器 `%tid/%ntid/%ctaid/%nctaid/%laneid/%lanemask/%warpid/%clock/%clock64/%globaltimer`（断言正确 OpenCL 内建映射）；`prefetch/prefetchu/createpolicy/nop/trap/discard` 等 hint；全部 5 种受支持 `mma` 与多种 `ldmatrix` 形式；`tex.2d` 回退 helper；非 `%` 寄存器/谓词标识符等。每个用例均断言 `rc=0`、`err==""`、OCL 非空、含 `__kernel`、不含 `unsupported ptx op` 与 `#error`、且关键映射子串出现在 **kernel 函数体切片**（排除 prelude 干扰）中。
  - `test_fixture_*` **24 个**：从仓库现有 `tests/c_suite/test_ptx_suite.cpp`（19）、`test_cufftw_jitlink.cpp`（3）、`test_driver_runtime.cpp`（1）、`test_graph_replay.cpp`（1）自动提取 PTX fixture，依次经过 `a770_fatbin_extract_ptx`、`a770_ptx_slice_single_entry`、`a770_ptx_translate_to_ocl` 验证零回归。
  - 其余 **20 个**结构性正向测试：谓词取反跳转、`setp` 双谓词别名/sink、非 `%` 内联汇编风格 `shfl` 与内存地址、`.param.u64` 无空格多函数调用、多函数嵌套 `.param` 暂存与非 void `trap` 返回 `_ret_val`、transitive `.func`/`.const` 切片、特殊长度注释/BOM/CRLF、精确规范 fingerprint probe 翻译、entry 计数与切片等。
- `test_ptx_diagnostics.py`：**75 个测试**。
  - `test_reject_*` **54 个**，覆盖 **23 类**明确不支持/危险/非法指令类别（超过 5~15 类要求），包括：未知 opcode、`wgmma`、`mbarrier`、`match`、`movmatrix`、`elect`、TF32 `mma` 多种形状/布局/元组不符、`ldmatrix` 形状与元组不符、`cp.async.bulk`/`cp.reduce.async.bulk`/bulk group 提交等待、`cp.async.mbarrier`、缺 `.ca/.cg`、`bar.arrive`/`barrier.arrive`/`bar.red`、`fence.proxy`/`cluster` scope/非法 `membar`、`shared::cluster` load/store、`cvta` cluster、`cluster` scope 原子、`atom` 未知操作/缺操作/`f64`/`f16` 非加/`f32 cas`/向量/参数个数不足、`red cas`、宽度 `b128`/`v16`/向量元组宽度不符/标量误给元组、未定义 `param`/`symbol`、`ld` sink、FP8 `cvt`/`cvt.pack`、`setp`/`vote`/`redux` 未知操作、非法 `mul24`/`mad24`、间接 `bra`。每条均断言：`rc == -1`、输出 buffer 与长度被清空、`err` 非空且含精确 `"kernel 'probe', line 11:"`、`reason` 子串、`opcode` 子串以及**完整原始指令行文本**。
  - `test_boundary_*` **15 个**（每个在**独立子进程**运行，带 30 秒超时，验证不崩溃、不死循环、不抛未处理异常）：`NULL` 输入、空串、纯注释、未闭合函数体/嵌套块、非法字符、缺 `;`、坏参数表、坏谓词、512 层深嵌套、未闭合 `[`、`PredPair` 后跟数字、非法内存偏移、操作数后尾随垃圾、未闭合 `call` 参数括号。
  - 其余 **6 个**结构化测试：CRLF 下行号与原行尾注释保留、深层缩进块内第 12 行精确定位、超长行 240 字符摘录截断安全、好坏 entry 共存时的单 entry 隔离编译与整模块拒绝、`wgmma` 可达 helper 诊断与无关 entry 隔离、TF32/`cp.async.bulk`/`atom.f64` 在 **ocloc 之前**返回 `-4` 且带翻译失败前缀、并且**失败前后缓存目录内 `.a770bin` 文件数不变**（证明未调用 ocloc、未写污染缓存）。
- `test_ptx_e2e_ocloc.py`：**4 个测试方法**（含 `subTest` 展开共 12 个子测试），真实 `ocloc` 在 A770 `dg2` 上编译 native binary：
  - `test_compile_single_entry_10_normal_kernels_and_cache`：用 `a770_ptx_compile_single_entry` 编译 **10 个覆盖不同特性的正常 kernel**（FP32 向量 FMA、整数进位链+`mul24`/`lop3`/`bfi`/`shf` 位运算、FP64 df64 数学与转换、FP16/BF16 算术与转换、静态 shared+`bar.sync`+整数/浮点/half/64 位/`acq_rel` 原子+fence、warp `shfl/vote/redux/activemask`+`bar.warp.sync`、带 cache policy/`L2::128B`/`ignore-src` 的 `cp.async`+hints、shared 上 `ldmatrix`+`mma`、两级 `.func` 参数与返回值调用链、含双谓词与多层标签循环的分支结构）。每个都断言首次 `rc=0` 且 `was_cache_hit=0`、模块 kernel 数=1、native binary 指针与大小非 0、OCL 源码含 kernel 名；第二次相同编译断言 `was_cache_hit=1` 且二进制大小一致；并断言目录内恰好 10 个 `.a770bin` 文件。
  - `test_compile_image_multi_kernel_whole_module`：`a770_ptx_compile_image`（`is_opencl_source=0` 自动识别 PTX）整模块编译含 **3 个 `.entry`** 的模块成功（`count==3`、binary 非空、二次命中缓存）。
  - `test_cache_dirs_are_independent`：两个不同全新缓存目录互不命中旧缓存（每次首次都 `hit=False` 并各自写 1 个 `.a770bin`）。
  - `test_unsupported_ptx_rejected_pre_ocloc`：`cp.async.bulk` 单 entry 编译返回 `-4`，信息含 `"PTX single-entry translation failed for '...'"` 与 `cp.async.bulk`、行号，且不产生任何 `.a770bin` 缓存文件。
  - 合计在测试过程中有 **13 个不同单 entry kernel**（10 个 E2E kernel + `dir_k` + 诊断测试的 `good` 与 `other_ok`）通过 `compile_single_entry` 编译出 native binary，另有 **1 个含 3 个 kernel 的整模块**经 `compile_image` 编译成功，即 **共 16 个正常 kernel 经真实 ocloc 编译成功**；另有多次缓存命中验证与多次 `-4` 前置拒绝验证。全程 0 skip（`ocloc64.dll` 全部真实加载成功）。

### 5.2 实测运行命令与原始输出

1. 标准 unittest discovery（工作目录为本 worktree 根）：
   ```
   $ python -B -m unittest discover -s tests/ptx_unit_tests -v
   ----------------------------------------------------------------------
   Ran 367 tests in 16.535s

   OK
   ```
   （另在开发中也验证过包路径运行 `python -B -m unittest tests.ptx_unit_tests.test_ptx_compat tests.ptx_unit_tests.test_ptx_diagnostics tests.ptx_unit_tests.test_ptx_e2e_ocloc` 输出 `Ran 367 tests` / `OK`；上面列出的 `16.535s` 是在清理全部临时审计产物后、对最终提交内容实测得到的输出。）
2. pytest（本机系统 Python 未装 pytest，使用本机已有 `G:\cuda-a770-testbed\venvs\xpu-daily\Scripts\python.exe`，只读运行，加 `-B -p no:cacheprovider` 不写入任何缓存/字节码）：
   ```
   $ <venv>\python.exe -B -m pytest -p no:cacheprovider tests/ptx_unit_tests -q
   367 passed, 1 warning, 12 subtests passed in 19.34s
   ```
   （唯一 warning 来自外部环境 `anyio` pytest 插件的弃用提示，与 PTX 代码无关。）
   - **总计：367 个测试用例，通过 367，失败 0，错误 0，跳过 0（skip = 0）。**
   - 上述命令均在最新一次官方 `scripts\with_oneapi.bat` 编译出的 `build/bin/Release/cuda_a770_ptx.dll` 上运行通过。

### 5.3 审计期额外真实语料验证（临时脚本在 `build/scratch/`，不提交、测试不依赖）

为量化“绝不误伤真实应用”，除提交的 367 个自包含单测外，还在审计过程中做了两组大规模对照实验（用 `HEAD` 源码单独编译的基线 `cuda_a770_ptx` 作对照，基线 DLL 放 `build/scratch/` 下，审计后已清理）：

1. **498 个 PTX 模块对照**（99 个来自测试台生产/调试缓存的真实 `.ptx`、从 `ggml-cuda.dll` fatbin 抽取的 168 个模块（含 FlashAttention 大 kernel）、仓库 `tests/` C++ PTX fixture，以及 200 个 ZLUDA 参考 PTX 测试文件）：
   - 基线 `38832ee`：498 个模块翻译返回 `rc=0`（但其中大量模块内含 `unsupported ptx op` 注释、`(uintptr_t)(0)` 空指针访存、TF32 当 f16 算等**静默错译**）。
   - 前作者未修改代码：**330 / 498** 被错误拒绝。
   - 本次最终审计代码：457 / 498 翻译成功（`rc=0`，0 个 `unsupported ptx op` 注释）；其余 **41 个模块的拒绝全部是刻意且合理的**，且每个都能定位到基线原本静默算错/漏掉的指令：
     - 16 个模块含 TF32 `mma.m16n8k8`（基线按 f16 计算）；
     - 12 个模块含 `movmatrix.sync.aligned.m8n8.trans.b16`（基线只写注释、不写目的寄存器）；
     - 2 个模块含 `bmsk.clamp.b32`（基线未实现写注释）；
     - 2 个模块含 `bar.red.or/and.pred`（基线只做 `barrier()` 不算谓词结果）；
     - 5 个模块含 FP8 `e4m3x2`/`e5m2x2` 或 `cvt.pack`（基线类型/参数处理错误）；
     - 1 个含 `match.any.sync.b32`、1 个含 `vshr`（基线均未实现只写注释）；
     - 2 个为 PTX 6.x 古旧 `.reg .v2` 向量变量的非元组向量 load（`ptxas` 对普通标量寄存器也报 `Result vector expected`，基线 `ld` 分支对此形态不生成任何赋值、留下未初始化值）。
   - 其余像 `trap`（105+ 处）、`bar.warp.sync -1`、`bar.warp.sync %r`、`membar.sys`、`ld.acquire.gpu`、`ld.relaxed.gpu`、`atom.relaxed.gpu`、非 `%` 寄存器与谓词、`ldmatrix` 省略 `.shared` 或修饰符顺序变化等**全部恢复兼容**，没有一个出现在最终拒绝集中。
2. **本机 CCCL / PyTorch / cuPy 头文件内联 `asm` 指令扫描**（10,270 个头文件中提取 1,988 条可实例化的独立 PTX 指令模板，替换 `%[name]` 占位符后在 `dg2`/`.version 8.5` 包装下调用 `translate`）：
   - 最终翻译器接受 **756 条**，明确拒绝 **1,232 条**。
   - 被拒的 1,232 条中，**1,002 条**在基线中本来就只生成 `/* unsupported ptx op */` 注释（`tcgen05` 498 条、`multimem` 310 条、`mbarrier` 63 条、`tensormap` 26 条等未实现的 Hopper+/新指令族）；剩下 **230 条**无基线注释，但逐类核对全部是基线的静默错译且属于本次有意拒绝的范围，**0 例外**：
     - 175 条：`.cluster` scope 或 `shared::cluster` 地址空间（集群 DSMEM 语义，基线错误当成普通全局访存）；
     - 33 条：`cp.reduce.async.bulk` / `cp.async.bulk` / `st.bulk`（TMA bulk 拷贝/归约，基线直接跳过或错误按普通 `cp` 处理）；
     - 15 条：`atom.add...f64`（基线把 double 位模式按整数相加）；
     - 4 条：`fence.proxy.tensormap...`（基线 fence 分支忽略 proxy 参数）；
     - 3 条：`cp.async.mbarrier.arrive`（基线错误跳过 mbarrier 到达语义）。
3. **语法与语义的外部基准核对**（全部本地工具/本地源码，不联网）：
   - 用本机 `nvidia/cuda_nvcc` 包内的 `ptxas.exe`（CUDA 12 工具链）实测了 90+ 个边界 PTX 语法片段，确认哪些修饰符必需（`mul24` 的 `.lo/.hi`、`cp.async` 的 `.ca/.cg`、`ldmatrix` 的 `.xN`）、哪些组合非法（`mul24.sat`、`mad24.lo.sat`、向量标量目的、`ld` sink、方括号内双寄存器偏移）、哪些标签/指令格式合法（`_L_1:` 标签合法而 `.L_1:` 非合法标签、`.pragma` 需要 `;`），使翻译器接受范围与拒绝范围都有 `ptxas` 事实依据。
   - `mul24` 四组测试向量与 ZLUDA 参考期望值逐位一致；`setp` 双目的 `BoolOp` 公式与 ZLUDA 实现源码及参考向量一致。
