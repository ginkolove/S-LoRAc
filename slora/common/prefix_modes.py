"""Canonical experiment names and backwards-compatible mode aliases."""

FULL_REPREFILL = "full-reprefill"
ACTIVE_REPREFILL = "active-reprefill"
CPU_READ = "cpu-read"
IMPRESS = "impress"
ATTENTIONSTORE = "attentionstore"
HCACHE = "hcache"
CPU_FIXED = "cpu-read-fixed2"
CPU_FIXED_R64 = "cpu-read-fixed1-r64"
CPU_PIN_COUNTS = {CPU_FIXED: 2, CPU_FIXED_R64: 1}
CPU_MODES = (CPU_READ, *CPU_PIN_COUNTS, IMPRESS, ATTENTIONSTORE, HCACHE)
FULL_RECONSTRUCT = "minikv-full_reconstruct"
LAYER_SERIAL = "minikv-layer_serial"
LAYER_SERIAL_BINGXING = "layer_serial_bingxing"
LAYER_SERIAL_ATTENTIONSTORE = "layer_serial_attentionstore"
LAYER_RETAINED = "minikv-layer_retained"
LAYER_PREFETCH = "layer_prefetch"
LAYER_ADAPTIVE = "minikv-adaptive"
BOUNDED_RECONSTRUCT_MODES = (LAYER_SERIAL, LAYER_SERIAL_BINGXING, LAYER_PREFETCH, LAYER_RETAINED, LAYER_ADAPTIVE)
# Default K and V grid caps, in workers per SM, for uniform paged reconstruction.
PAGED_WORKERS_PER_SM = {8: (16, 24), 16: (24, 24), 32: (6, 24), 64: (12, 12)}
PAGED_RECONSTRUCTION_RANKS = tuple(PAGED_WORKERS_PER_SM)

PREFILL_BUILD_MODES = (FULL_REPREFILL, ACTIVE_REPREFILL)
# Full-size GPU entries produced without a static MiniKV region.
FULL_REPREFILL_MODES = PREFILL_BUILD_MODES + CPU_MODES
ATTENTIONSTORE_MODES = (ATTENTIONSTORE, LAYER_SERIAL_ATTENTIONSTORE)
HOST_PREFIX_MODES = CPU_MODES + (LAYER_SERIAL_ATTENTIONSTORE,)
FULL_PROMPT_MODES = FULL_REPREFILL_MODES + (LAYER_SERIAL_ATTENTIONSTORE,)
FULL_PREFIX_CACHE_MODES = FULL_REPREFILL_MODES + (FULL_RECONSTRUCT,)
PREFIX_MODES = FULL_PREFIX_CACHE_MODES + (LAYER_SERIAL, LAYER_SERIAL_BINGXING, LAYER_SERIAL_ATTENTIONSTORE,
                                          LAYER_PREFETCH, LAYER_RETAINED, LAYER_ADAPTIVE)
SOURCE_COMPARISON_MODES = (ACTIVE_REPREFILL, CPU_READ, CPU_FIXED, FULL_RECONSTRUCT, LAYER_SERIAL)

_ALIASES = {mode: mode for mode in PREFIX_MODES}
_ALIASES["minikv-layer_serial_bingxing"] = LAYER_SERIAL_BINGXING
_ALIASES.update(full=FULL_REPREFILL, full_reprefill=FULL_REPREFILL,
                full_reconstruct=FULL_RECONSTRUCT, layer_serial=LAYER_SERIAL,
                layer_retained=LAYER_RETAINED)


def normalize_prefix_mode(mode):
    try:
        return _ALIASES[mode]
    except KeyError:
        raise ValueError("unknown prefix mode: %s" % mode) from None


def add_dummy_lora_host_argument(parser):
    parser.add_argument("--dummy-lora-host-gib", type=int, metavar="GiB",
                        help="Cap host storage of generated LoRA weights. Excess logical adapters "
                             "share physical host weights of the same rank.")


def add_reconstruction_arguments(parser, *, server=False):
    prefix = "--lowra-reconstruction-" if server else "--reconstruction-"
    parser.add_argument(prefix + "kernel", choices=("auto", "bounded"),
                        help="Defaults to bounded for layer_serial_bingxing and full reconstruction with "
                             "v1cache-jenga2 or fullprefix-v0. Explicit auto selects the original paged kernels.")
    parser.add_argument(prefix + "rank", type=int, choices=PAGED_RECONSTRUCTION_RANKS,
                        help="Paged bounded tuning profile (default 64). Select 8, 16 or 32 for a matching uniform batch.")
    parser.add_argument(prefix + "workers", type=int,
                        help="Override both bounded worker limits. The default paged limits depend on the rank profile.")


def resolve_reconstruction_options(mode, kernel=None, workers=None, rank=None, *, full_reconstruct_layout="resident"):
    paged = mode == LAYER_SERIAL_BINGXING or (mode == FULL_RECONSTRUCT and
                                              full_reconstruct_layout in (V1CACHE_JENGA2, FULLPREFIX_V0))
    if kernel is None:
        kernel = "bounded" if paged else "auto"
    if kernel not in ("auto", "bounded"):
        raise ValueError("unknown LowRA reconstruction kernel")
    if kernel == "bounded" and not paged and mode not in BOUNDED_RECONSTRUCT_MODES:
        raise ValueError("bounded reconstruction requires a supported layer mode "
                         "or the v1cache-jenga2 or fullprefix-v0 layout")
    if workers is not None and (kernel != "bounded" or not isinstance(workers, int) or workers <= 0):
        raise ValueError("reconstruction-workers requires bounded and a positive integer")
    if paged and kernel == "bounded":
        if rank is None:
            rank = 64
        if rank not in PAGED_RECONSTRUCTION_RANKS:
            raise ValueError("paged reconstruction-rank must be 8, 16, 32 or 64")
    elif rank is not None:
        raise ValueError("reconstruction-rank requires bounded reconstruction in layer_serial_bingxing, "
                         "v1cache-jenga2 or fullprefix-v0")
    return kernel, rank


def layer_workspace_banks(mode, layer_count):
    return min(2, layer_count) if mode == LAYER_SERIAL_ATTENTIONSTORE else 1


V1CACHE_JENGA = "v1cache-jenga"
V1CACHE_JENGA1 = "v1cache-jenga1"
V1CACHE_JENGA2 = "v1cache-jenga2"
FULLPREFIX_V0 = "fullprefix-v0"
DEFAULT_FULLPREFIX_BUFFER_LAYERS = 1
DYNAMIC_BASE_LAYOUTS = (V1CACHE_JENGA1, V1CACHE_JENGA2)
V1CACHE_JENGA_LAYOUTS = (V1CACHE_JENGA, *DYNAMIC_BASE_LAYOUTS, FULLPREFIX_V0)
PINGPONG_LAYOUTS = ("resident-pingpong", "v1cache-pingpong")
PACKED_V1CACHE_LAYOUTS = ("v1cache", "v1cache-pingpong", *V1CACHE_JENGA_LAYOUTS)
V1CACHE_LAYOUTS = (*PACKED_V1CACHE_LAYOUTS, "v1cache-contiguous")
B_FIRST_LAYOUTS = (*V1CACHE_LAYOUTS, "resident-pingpong")
STREAMED_RECONSTRUCT_LAYOUTS = ("streamed", *B_FIRST_LAYOUTS)
CPU_BASELINE = "cpu-baseline"
CPU_ZERO = "cpu-zero"
TOPPINGS = "toppings"
TOPPINGS_ONE = "toppings-one"
TOPPINGS_JENGA = "toppings-jenga"
TOPPINGS_LAYOUTS = (TOPPINGS, TOPPINGS_ONE, TOPPINGS_JENGA)
TOKEN_ROW_MINI_LAYOUTS = (CPU_ZERO, TOPPINGS, TOPPINGS_ONE)
CPU_FULL_UPLOAD_LAYOUTS = (CPU_BASELINE, CPU_ZERO, *TOPPINGS_LAYOUTS)
POOLED_MINI_LAYOUTS = (*CPU_FULL_UPLOAD_LAYOUTS, *V1CACHE_JENGA_LAYOUTS)
FULL_RECONSTRUCT_LAYOUTS = ("resident", *CPU_FULL_UPLOAD_LAYOUTS, *STREAMED_RECONSTRUCT_LAYOUTS)


def prefix_storage_layout(mode, full_reconstruct_layout="resident"):
    """The serial streaming mode shares Jenga2's source format and physical slot layout."""
    return V1CACHE_JENGA2 if mode == LAYER_SERIAL_BINGXING else full_reconstruct_layout


def mini_kv_slots(prefix_len, rank, slot_width, layout=CPU_BASELINE):
    """All-layer slots for one adapter, with MiniK and MiniV in separate banks."""
    if layout in TOKEN_ROW_MINI_LAYOUTS:
        if rank > slot_width:
            raise ValueError(f"{layout} MiniKV rank {rank} exceeds KV slot width {slot_width}")
        return prefix_len
    return (prefix_len * rank + slot_width - 1) // slot_width


def fullprefix_buffer_slots(prefix_len, layers, depth):
    """One staged K and V layer per bank, measured in all-layer token slots."""
    if depth not in (1, 2, 3) or layers <= 0:
        raise ValueError("fullprefix-v0 needs 1, 2 or 3 buffer layers and a positive model layer count")
    return (prefix_len * min(depth, layers) + layers - 1) // layers


def add_full_reconstruct_layout_argument(parser):
    parser.add_argument("--full-reconstruct-layout", choices=FULL_RECONSTRUCT_LAYOUTS, default="resident",
                        help="resident keeps sources on GPU; streamed stages later MiniKV layers. "
                             "v1cache adds B-first scheduling, contiguous-first adapter allocation "
                             "and K/V/Q/O packing. v1cache-contiguous tests allocation alone "
                             "with the same B-first schedule. resident-pingpong and v1cache-pingpong "
                             "alternate two all-adapter MiniKV banks and restore layer 0 at the tail, "
                             "using original and V1cache weight layout respectively. "
                             "cpu-baseline keeps BaseKV in the unified pool and uploads complete "
                             "host MiniKV and cold LoRA weights before reconstruction. "
                             "cpu-zero uses the same upload order with one temporary KV slot per "
                             "MiniKV token and admits only when private KV fits alongside the full build. "
                             "toppings uses the same slots and admission as cpu-zero, with CPU prefix "
                             "reconstruction during input upload and GPU reconstruction during result upload. "
                             "toppings-one uploads MiniK and MiniV together once per layer, then scatters "
                             "them into the allocated token slots on GPU. "
                             "v1cache-jenga streams all MiniKV layers and K/V B into the pool during "
                             "reconstruction. v1cache-jenga1 allocates shared BaseKV from dynamic slots "
                             "and streams every layer's reconstruction inputs before the query weights. "
                             "v1cache-jenga2 sends MiniK/B_K first and fuses K reconstruction with RoPE "
                             "while MiniV/B_V are copied, with the same pooled storage and query-weight tail. "
                             "fullprefix-v0 also streams shared BaseK and BaseV from pinned CPU memory. "
                             "toppings-jenga pairs CPU assistance with cpu-baseline's "
                             "compact temporary MiniKV slots.")
    parser.add_argument("--fullprefix-buffer-layers", type=int, choices=(1, 2, 3),
                        default=DEFAULT_FULLPREFIX_BUFFER_LAYERS,
                        help="Number of shared GPU BaseK/BaseV layer pairs for fullprefix-v0 (default %(default)s).")
    parser.add_argument("--streamed-kv-b-first", action="store_true",
                        help="During layer i reconstruction, prefetch layer i+1 K/V LoRA-B and MiniKV "
                             "before spending the remaining copy budget on query weights.")


def add_impress_read_argument(parser):
    parser.add_argument("--impress-read-percent", type=int, choices=range(101), metavar="0..100",
                        help="Percentage of prefix positions that Impress copies from CPU (default 50).")


def add_prefix_ssd_argument(parser):
    parser.add_argument("--prefix-ssd-dir", metavar="DIR",
                        help="Spill prefixes to SSD under the 400 GiB host budget. HCache stores "
                             "distinct per-adapter hidden states by default. For SSD-only HCache use --cpu-prefix-pool-gb 0. "
                             "AttentionStore/Impress replay a shared KV file.")
    parser.add_argument("--hcache-share-ssd", action="store_true",
                        help="Replay all spilled HCache prefixes from one adapter's hidden states for I/O benchmarking.")


def validate_host_prefix_cap(mode, cap, ssd_dir):
    if mode == HCACHE and ssd_dir is not None and cap == 0:
        return
    if mode not in HOST_PREFIX_MODES or cap <= 0:
        raise ValueError("--cpu-prefix-pool-gb needs a positive cap in a host prefix mode, "
                         "or zero for HCache with --prefix-ssd-dir")
