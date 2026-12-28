"""Every PolyStrata setting the manager shows: where it is stored, its default, what it does, what to pick.

Sources: `strata-poly --help` (engine flags and defaults), serve/runconfig.py and serve/server_parts/http_api.py
(server keys), the engine source (defaults it computes), and the model's own file (trained context length).

key:  "--flag" = engine flag in the config's "args"; "cfg:name" = top-level config key; "sampling:name" = key of
      the config's "sampling" block; "env:name" = key in the engine's environment.
kind: flag (on when present) | noflag (on when ABSENT, e.g. MTP = no --no-draft) | int | float | text | choice | cbool
      (config true/false) | slider (int with range lo..hi; at the default value it counts as unset).
default, help, rec, rec_value, lo, hi: text, or a function of the context the manager reads for the selected model
      (cpus, p_threads, e_threads, vram_mib, ram_free_mib, model_mib, model_ctx), so they fit any machine and model.
"""
import sys
from dataclasses import dataclass
from pathlib import Path


def threads_default(cpus):
    """The engine's own default (cpu_topology.hpp): 70% of the usable CPUs, rounded."""
    return max(1, (cpus * 7 + 5) // 10)


def vram_reserve(ctx):
    """The engine's automatic VRAM reserve (strata-poly --help), for this card, this RAM and this model's files."""
    v = ctx.get("vram_mib")
    if not v:
        return "automatic: 256-1024 MB, depending on the card"
    if ctx.get("model_mib") and ctx.get("ram_free_mib", 0) < ctx["model_mib"] + 4096:
        return f"automatic: {min(1024, max(512, v // 16))} MB (1/16 of the card, kept: free RAM is tight for this model)"
    r = min(768, max(256, v // 32))
    return f"automatic: {r} MB at load, {max(256, r // 2)} MB after the first answer"


def cpu_text(ctx):
    p, e = ctx.get("p_threads"), ctx.get("e_threads")
    return (f"This CPU: {ctx['cpus']} threads, {p} on performance cores and {e} on efficiency cores." if p and e
            else f"This CPU: {ctx['cpus']} threads.")


def ctx_help(ctx):
    n = ctx.get("model_ctx")
    return ("The longest conversation the model can hold, in tokens (a token is about 3/4 of a word). Memory for it is "
            "taken as the conversation grows, so a large limit costs nothing until a chat actually gets long; then it "
            "takes VRAM, and RAM once VRAM is full."
            + (f" This model's file allows up to {n:,} tokens; past the model's native length the engine also needs "
               "rope scaling, which setup adds when you pick such a length there." if n else ""))


# model types (GGUF general.architecture) as the engine names them
QWEN35, QWEN4, INKLING, GEMMA4 = ("qwen35moe", "clover_moe"), ("qwen4exp",), ("inkling2", "inkling2_loop"), ("gemma4",)
BASIN_MODELS = QWEN35 + QWEN4 + INKLING + ("nemochonk",)
INKLING_BELL = "env:STRATA_POLY_INKLING_BELL_MULTI"


def kv_formats(ctx):
    """The --kv formats the engine takes for this model and card (engine.cpp refuses the others), and knows of."""
    a = ctx.get("arch")
    ampere = (ctx.get("sm") or 0) >= 8
    if a in GEMMA4:
        return ("fp16", "int8", "int8k") if "int8k" in (ctx.get("engine_flags") or ()) else ("fp16",)
    if a == "nemochonk":
        return ("fp16", "q8_0") if "nano-q8" in (ctx.get("engine_flags") or ()) else ("fp16",)
    if a in INKLING:
        if sys.platform == "darwin":
            return ("fp16",)
        return ("fp16", "q8_0") + (("q4_0", "fp8") if ampere else ())
    big = a in QWEN35 + QWEN4
    flags = ctx.get("engine_flags")
    nvfp4 = "nvfp4" in (flags or ()) if sys.platform == "darwin" else ampere and (flags is None or "nvfp4" in flags)
    return (("fp16",) + (("q8_0",) if big or a in ("kolibri1", "flint", "lfm2moe", "laguna") else ())
            + (("q4_0",) if big else ()) + (("k8v4",) if a in QWEN4 and "k8v4" in (flags or ()) else ())
            + (("nvfp4",) if a in QWEN4 and nvfp4 else ()))


def effort_default(ctx):
    qwen4 = ctx.get("arch") in QWEN4
    if "cfg:qwen4_same_prefix" in ctx.get("server_keys", ()):
        return "start unless sharing across modes" if qwen4 else "start"
    if not ctx.get("auto_effort"):
        return "start"
    return "end" if qwen4 else "end with prompt sharing or parked chats, otherwise start"


def effort_help(ctx):
    if ctx.get("arch") in QWEN4:
        if ctx.get("fixed_qwen4_effort"):
            return "This server always puts the thinking level at the start for Qwen4. It ignores a saved end setting."
        if "cfg:qwen4_same_prefix" in ctx.get("server_keys", ()):
            return "Qwen4 ignores end unless prompt reuse across thinking modes is enabled."
    return '"end" keeps the prompt reusable when the thinking level changes between requests.'


QWEN4_SAMPLING = {
    "sampling:temperature": "1.0 with thinking, 0.7 without",
    "sampling:top_p": "0.95 with thinking, 0.80 without",
    "sampling:top_k": "20 in either mode",
    "sampling:min_p": "0 in either mode",
    "sampling:presence_penalty": "0 with thinking, 1.5 without",
    "sampling:repetition_penalty": "1 in either mode",
}


@dataclass
class Setting:
    key: str
    label: str
    kind: str
    default: object         # what you get when it is not set, in words
    help: object
    rec: object = ""        # recommendation, in words ("" = none)
    rec_value: object = ""  # value the suggestion button sets ("" = none; "default" = unset)
    choices: object = ()    # or a function of ctx
    advanced: bool = False
    models: tuple = ()      # model types it works on (hidden for others unless set); () = all
    lo: object = 0          # slider range
    hi: object = 0


SECTIONS = []               # (title, [Setting])


def section(title, *settings):
    SECTIONS.append((title, list(settings)))


section(
    "Context and conversation memory",
    Setting("--max-context", "Context length", "int", "8192 tokens", ctx_help,
            "Allow at least 16 tokens and room for the prompt and reply. With a block cache, longer limits reserve more RAM at startup."),
    Setting("--kv", "Conversation memory format", "choice",
            lambda ctx: "auto, usually fp16" if ctx.get("arch") == "nemochonk" else "fp16",
            lambda ctx: "Gemma 4 can store both keys and values in 8 bits (int8), or only keys (int8k). "
            "The latter keeps values at fp16. Either can change answers." if ctx.get("arch") in GEMMA4 else
            "fp16 keeps full precision. q8_0 and fp8 roughly halve VRAM use. q4_0 and nvfp4 use roughly a quarter. "
            + ("k8v4 stores keys in 8 bits and values in 4. " if "k8v4" in kv_formats(ctx) else "")
            + "Lower precision can change answers. BasinKV has separate format settings.",
            lambda ctx: "" if "q8_0" not in kv_formats(ctx) else
            "Try q8_0 to save GPU memory on long chats. Leave unset for automatic selection." if ctx.get("arch") == "nemochonk"
            else "Use q8_0 for a balance of memory and precision.",
            lambda ctx: "q8_0" if ctx.get("arch") != "nemochonk" and "q8_0" in kv_formats(ctx) else "", choices=kv_formats),
    Setting("--kv-whole", "Reserve full context at load", "flag", "off",
            "Takes VRAM for the whole context length at start instead of as the chat grows. Fewer surprises late in a "
            "long chat, but less VRAM for the model the rest of the time, so shorter chats are slower.",
            "Off.", "default"),
    Setting("--kv-resident", "Conversation memory kept on GPU", "int", "0 = all of it on the GPU",
            "Keeps only this many tokens of conversation memory in VRAM and streams the rest from RAM. Saves VRAM on "
            "very long chats at some speed cost.",
            "Leave unset unless VRAM runs out on long chats.", "default", models=QWEN35 + QWEN4),
    Setting("--kv-block-cache", "GPU cache size in blocks", "int", "off",
            "Keep Qwen4 conversation memory in RAM (file-backed on Metal) and cache this many blocks per layer on the GPU. "
            "Metal requires fp16, q8_0 or nvfp4. "
            "Use multiples of 32 from 1024 to 1048576. Incompatible with BasinKV and GPU token limits. "
            "Full reservation and parallel requests disable it. The cache reserves RAM for the entire context at load. "
            "PolyStrata suggests this over BasinKV when the selected blocks must retain their original precision.",
            "Leave off for short chats. For one long chat, try 4096 blocks with context above 22,528 tokens.", models=QWEN4),
    Setting("--kv-block-stage-above", "Move long prompts to RAM after", "int", "1024 tokens",
            "With the block cache, move prompts this long to RAM after reading. 0 uses the cache from the start.",
            advanced=True, models=QWEN4),
    Setting("--basinkv", "BasinKV long-context offload", "flag", "off",
            "Experimental: keeps a small part of the conversation memory on the GPU and moves the rest to RAM, picking "
            "the parts that matter for each step. PolyStrata suggests BasinKV when reply speed matters most and "
            "approximate recall is acceptable. It can miss occurrences in a long document.",
            "Off, unless VRAM runs out on long chats.", "default", models=BASIN_MODELS),
    Setting("--basinkv-resident", "BasinKV: tokens kept on GPU", "int", "2048 per layer",
            "BasinKV only: how many recent tokens stay on the GPU (multiple of 256).", advanced=True,
            models=BASIN_MODELS),
    Setting("--basinkv-cap", "BasinKV: blocks fetched per step", "int", "8",
            "BasinKV only: most memory blocks pulled from RAM per step (1-64). Higher is more accurate, slower.",
            advanced=True, models=BASIN_MODELS),
    Setting("--basinkv-index", "BasinKV: index type", "choice", "quest",
            "BasinKV only: how it picks the blocks to fetch.", choices=("quest", "sphere"), advanced=True,
            models=BASIN_MODELS),
    Setting("--basinkv-alpha", "BasinKV Quest radius weight", "float", "automatic",
            "Controls how Quest ranks memory blocks. Enter 0 to 1, or leave automatic. The engine uses 0.25 "
            "for attention heads with at least 256 dimensions and 1 otherwise.", advanced=True, models=BASIN_MODELS),
    Setting("--basinkv-beta", "BasinKV sphere radius weight", "float", "0.10",
            "Controls how the sphere index ranks memory blocks. Enter zero or more.",
            advanced=True, models=BASIN_MODELS),
    Setting("--basinkv-kv-quant", "BasinKV: RAM storage format", "choice", "int8",
            "BasinKV only: format of the conversation memory kept in RAM.", choices=("int8", "wht_int4"), advanced=True,
            models=BASIN_MODELS),
    Setting("--basinkv-hot-quant", "BasinKV GPU format", "choice", "fp16",
            "With BasinKV, q8_0 nearly halves the memory for recent tokens. Leave the regular memory format at default.",
            choices=("fp16", "q8_0"), models=QWEN35 + QWEN4),
    Setting("--basinkv-pool-mib", "Shared BasinKV memory", "text", "off",
            "Share one RAM pool across requests instead of reserving space for each chat. Enter auto or a size "
            "in MiB. A request can fail if the pool fills up. Requires BasinKV.", advanced=True, models=QWEN35 + QWEN4 + ("nemochonk",)),
    Setting("--basinkv-qsa", "BasinKV: use the model's own index", "flag", "off",
            "BasinKV only: picks the blocks with Qwen4's own attention index instead of the index type above. It keeps "
            "that index in VRAM.", advanced=True, models=QWEN4),
)

section(
    "Speed",
    Setting("--no-draft", "Drafting", "noflag", "on",
            "The model guesses ahead with its built-in MTP layer or an external drafter. When the "
            "guesses are right, replies come much faster. By default, drafting runs at temperature zero. Leviathan "
            "also allows drafting with sampling.",
            "On (PolyStrata's default).", "default"),
    Setting("--window", "Draft window", "int", "8 tokens",
            "Check 1 to 8 tokens at once, including the known token. 0 uses the model default. 1 turns guessing off. "
            "The engine adjusts how many guesses to try as it learns their cost.",
            "Leave unset so the engine can try wider windows when all experts fit in VRAM.", "default"),
    Setting("--lookup", "Repeat lookup", "int", "3 (0 = off)",
            "Also guesses the next words by finding an earlier place where the last few words appeared. Helps with "
            "code and quoted text.", "Leave unset.", "default"),
    Setting("--draft-model", "External drafter", "text", "none (built-in draft layer)",
            "Path to a separate draft model. Recent engines ignore this path when drafting is off. "
            "On Qwen4, clear it to return to the embedded MTP layer."),
    Setting("--dflash2-conf-cut", "DFlash2 confidence cutoff", "text", "off",
            "Stop drafting when cumulative confidence falls below this threshold. Enter auto, on, off or a number "
            "from 0 to 1. Only affects DFlash2. Parallel decoding requires the engine's separate "
            "STRATA_POLY_BATCH_DF2_CONF_CUT opt-in.", advanced=True, models=QWEN4),
    Setting("--draft-vocab", "Draft vocabulary", "int",
            lambda ctx: "131072 tokens" if ctx.get("arch") in QWEN35 + QWEN4 else "all of it",
            "The draft layer only guesses among the first N tokens of the vocabulary (0 = all). "
            "Qwen4 DFlash2 can use the full vocabulary on Metal or with shortlist screening.", advanced=True),
    Setting("--draft-vocab-file", "Draft word list", "text", "none",
            lambda ctx: f"PolyStrata ships an English and Chinese word list at {ctx['draft_vocab']}. "
            "Use it instead of a numeric draft vocabulary. " +
            ("Works with parallel drafting." if "--batch-mtp-max-seqs" in (ctx.get("engine_flags") or ())
             else "Avoid combining with parallel drafting on older engines."),
            lambda ctx: "Use the supplied list with Smaller draft head." if Path(ctx["draft_vocab"]).is_file() else "",
            lambda ctx: ctx["draft_vocab"] if Path(ctx["draft_vocab"]).is_file() else "", models=QWEN4),
    Setting("--draft-head-q4", "Smaller draft head", "flag", "off",
            "Use 4-bit weights for guesses on CUDA or HIP. This takes about 117 MiB with the supplied list. "
            "Native CUDA drafting can read the original weights directly, so switching this on can cost extra VRAM.",
            "Try with the supplied list for speed. Leave off if VRAM is tight.", "on", models=QWEN4),
    Setting("--mtp-window", "MTP window", "int",
            lambda ctx: "8 with a draft window of 8, otherwise up to 4" if ctx.get("arch") in QWEN4
            and (ctx.get("sm") or 8) >= 8 else "up to 4",
            "How many tokens the draft layer can check together, up to the draft window. Use 4 for the older behavior.",
            "Leave automatic so the engine can choose the window for this model.", "default", advanced=True),
    Setting("--leviathan", "Draft sampled replies (Leviathan)", "flag", "off",
            "Lets MTP, DMTP or DFlash2 guess ahead with temperature above zero. The model checks the guesses "
            "to preserve the sampling distribution.",
            "Try for sampled replies. Leave off at temperature zero."),
    Setting("--no-stochastic-mtp", "Randomize MTP guesses", "noflag", "on with Leviathan",
            "Under Leviathan, draw guesses from the top 16 candidates. Turn off to guess only the most likely token.",
            advanced=True),
    Setting("--draw-temp", "Draft temperature scale", "float", "0.4",
            "Scales randomness for guesses under Leviathan. The final sampling temperature stays the same.", advanced=True),
    Setting("--draft-screen", "Shortlist draft words", "flag", "off",
            "On CUDA or HIP, screen candidates at 2 bits and score the shortlist again at full precision.",
            "Turn off Smaller draft head first. Clear Draft word list to screen the full vocabulary.", advanced=True, models=QWEN4),
    Setting("--draft-cache-boost", "Draft layer cache priority", "float",
            lambda ctx: "2 (auto)" if sys.platform == "darwin" and "metal-draft-boost" in (ctx.get("engine_flags") or ()) else "1",
            "Multiply the draft layer’s priority for keeping experts in VRAM (1 to 16).", advanced=True),
    Setting("--snap-dtype", "Draft snapshot format", "choice", "f32",
            "fp16 and bf16 halve the VRAM used to roll back guesses, with less precision.",
            "Keep f32 unless draft snapshots use too much VRAM.", choices=("f32", "fp16", "bf16"), advanced=True),
    Setting("--dmtp", "Qwen4 DMTP folder", "text", "off",
            "Load a cascade drafter alongside native MTP. Pick the folder containing config.json and model.safetensors.",
            models=QWEN4),
    Setting("--dmtp-weights", "DMTP weight format", "choice", "auto",
            "Automatic picks a format for the GPU.", choices=("auto", "nvfp4", "q8", "bf16"), advanced=True, models=QWEN4),
    Setting("--dmtp-full-window", "DMTP attention window", "text", "auto",
            "Maximum tokens for full attention in layer 4. 0 removes the cap.", advanced=True, models=QWEN4),
    Setting("--dmtp-conf-cut", "DMTP confidence cutoff", "float", "automatic",
            "Stop guessing when confidence drops below this fraction (0 to 1, 0 disables).", advanced=True, models=QWEN4),
    *([Setting("--partial-window", "Partial cache draft window", "int", "automatic",
               "Metal only. Use 3 to 8 when experts do not all fit and Draft window is unset. "
               "PolyStrata recommends 16-bit draft snapshots with this option.", advanced=True)]
      if sys.platform == "darwin" else []),
    Setting("--threads", "CPU threads", "slider", lambda ctx: str(threads_default(ctx["cpus"])),
            lambda ctx: "CPU threads for the parts of the model that don't fit on the GPU. The default is 70% of the "
            "CPU, because more threads aren't faster: each layer waits for its slowest thread, and a thread that "
            "shares its core with another program is the slowest. PolyStrata measured 22 of 32 threads writing as "
            "fast as all 32, and 19-23% faster than 32 while another program used the CPU. " + cpu_text(ctx),
            "Leave at the default.", "default", lo=1, hi=lambda ctx: ctx["cpus"]),
    Setting("--pin-workers", "Pin CPU threads", "text", "off (system decides)",
            lambda ctx: "Keeps each thread on one CPU core. \"auto\" uses performance cores first, then efficiency "
            "cores; or a list like 2,4,6-9. Can help on CPUs with mixed core types"
            + (", which this one has." if ctx.get("e_threads") else "; this one has a single type.")),
    Setting("--prompt-batch", "Prompt batch size", "int", "1024 tokens",
            "Read 1 to 4096 prompt tokens at a time. Larger batches can read long prompts faster, at about 1.4 MB of VRAM per token. "
            "On Linux, recent engines can select 4096 automatically for a fully resident model on a 96 GiB Blackwell GPU.",
            "Leave unset.", "default"),
    Setting("--prompt-int8", "Faster prompts on RTX 20 cards", "flag", "off",
            "For NVIDIA RTX 20 series cards: reads prompts with 8-bit math, as newer cards already do. Faster prompts; "
            "answers can differ very slightly. No effect on RTX 30 and newer.", advanced=True,
            models=INKLING + GEMMA4 + QWEN4),
    Setting("--no-graphs", "Disable CUDA graphs", "flag", "off",
            "Runs the GPU work step by step instead of replaying recorded batches. For troubleshooting only; slower.",
            "Off.", "default", advanced=True),
)

section(
    "GPU and RAM",
    Setting("--disable-wddm-cliff-cap", "Ignore learned Windows VRAM limit", "flag", "off",
            "Stop learning and applying the saved CUDA memory limit. Live Windows budget checks and allocation "
            "rollback still apply.", advanced=True),
    Setting("--max-vram-mib", "Model VRAM limit (MiB)", "int",
            lambda ctx: ctx.get("max_vram") or "0 = off",
            "Limit the model’s GPU budget by keeping fewer experts in VRAM. Required allocations can still exceed "
            "the limit. Set 0 to override a limit from STRATA_MAX_VRAM_MIB."),
    Setting("--vram-reserve-mib", "VRAM left free", "int", vram_reserve,
            "VRAM, in MB, the engine leaves free for other programs (the desktop, browser). Everything else goes to the "
            "model. The default is one number, but the engine picks it itself: 1/32 of the card (256 to 768 MB) at "
            "load, halved after the first answer once it knows what the model really uses (never under 256 MB). When "
            "free RAM is tight it keeps 1/16 of the card (512 to 1024 MB) instead and doesn't halve it. A number "
            "here replaces all of that with a fixed amount.",
            "Leave unset. Raise it if other GPU programs stutter while the model runs.", "default"),
    Setting("--ram-experts-mib", "RAM held for the model", "int", "all of it if it fits, else free RAM minus 4 GB",
            "RAM for the parts of the model that don't fit on the GPU. Lower it to keep RAM for other programs: "
            "PolyStrata measured 3-14% slower replies with much less RAM held. -1 = all.",
            "Leave unset. When the model does not fit, the engine budgets for 4 GiB free.", "default"),
    Setting("--lock-experts", "Lock model in RAM", "flag", "off",
            "Stops the system from ever reclaiming that RAM. If the model takes most of the RAM, the desktop and "
            "other programs can run out and the whole machine can freeze, because locked memory can't be given back.",
            "Off.", "default"),
    Setting("--vram-pool", "Claim VRAM once", "flag", "off",
            "Takes all free VRAM at load and shares it between the model and the conversation memory as the chat "
            "grows, without giving any back.", "Off.", "default", advanced=True),
    *([Setting("--vram-pool-physical", "Use physical VRAM budget", "flag", "off",
               "Use free VRAM instead of the Windows budget. Older engines require Claim VRAM once. Only for "
               "a graphics card with no monitor attached.", "Off.", "default", advanced=True)] if sys.platform == "win32" else []),
    Setting("--expert-swaps", "Expert swaps while writing", "int",
            lambda ctx: ("128" if ctx.get("arch") in INKLING and sys.platform != "darwin" else "64")
            + (", fewer on slower PCIe links" if ctx.get("sm") else "") + " (0 = fixed cache)",
            "How many often-used model parts may move into VRAM while it writes, replacing ones used less.",
            "Leave unset.", "default", advanced=True),
    Setting("--no-gpu-experts", "Keep experts off the GPU", "flag", "off",
            "Runs all expert layers on the CPU. Much slower; for troubleshooting.", "Off.", "default", advanced=True),
    Setting("--ple-direct", "Direct engram table reads", "flag", "off",
            "For models with an engram (PLE) table: reads it straight from disk with a small cache instead of "
            "through the file cache. Saves RAM. New and opt-in.", models=QWEN4),
    Setting("--cold-expert-prefetch", "Read experts ahead of CPU use", "flag", "off",
            "Ask the operating system to read each expert before the CPU needs it. Applies only without a cold RAM pool.",
            advanced=True),
    Setting("--cold-lut-cache", "Repacked expert cache", "text", "auto",
            "For both LUT modes, auto saves repacked weights beside the GGUF. Enter off for RAM only, or a file path "
            "to move the cache. The engine treats on and 1 as file names. RAM use counts against the expert budget.",
            advanced=True),
    Setting("--pool-uncached", "Bypass file cache for experts", "flag", "off",
            "With a fixed RAM budget, Linux and macOS read experts directly into the space left after repacking. "
            "Windows uses cached reads even when this is on.", advanced=True),
    Setting("--prefill-prefetch", "Read experts ahead", "flag", "off",
            "Ask the operating system to read upcoming expert data while processing a prompt.", advanced=True),
    *([Setting("--swap-adaptive", "Adapt swaps to free RAM", "flag", "off",
               "Slow expert swaps when free memory runs low on Metal.", advanced=True)] if sys.platform == "darwin" else []),
    Setting("--cold-lut", "Repack RAM experts (LUT)", "flag", "off",
            "Repacks the model parts kept in RAM into a format that can be faster on the CPU. Experimental."),
    Setting("--cold-q2-lut", "Shrink RAM experts to 2-bit", "flag", "off",
            "Re-quantizes the model parts kept in RAM to 2 bits. Faster and smaller, but answers get worse.",
            "Off.", "default"),
    Setting("--cpu-share", "CPU share during prompts", "float", "decided by timing (0 = none)",
            "Share of the RAM-held experts the CPU computes while a prompt is read.", advanced=True),
    Setting("--stage-mib", "Prompt staging buffer", "int", "128 MB (grows on long reads)",
            "VRAM that RAM-held experts pass through while a prompt is read.", advanced=True),
    *([Setting("--stage-fit", "Size staging buffer automatically", "choice", "automatic with Metal tuning",
               "Fit experts into the staging buffer in balanced mode. A positive buffer size takes priority.",
               choices=("on", "off"), advanced=True),
       Setting("--moe-agg", "Group prompt batches by expert", "choice", "automatic with Metal tuning",
               "Process prompt batches that use the same experts together on Metal.",
               choices=("on", "off"), advanced=True)] if sys.platform == "darwin" else []),
    Setting("--stage-ahead", "Stage ahead from", "int", "1024 tokens (0 = never)",
            "From this many prompt tokens, copies experts before routing.", advanced=True),
    Setting("--stage-ring", "Staging ring", "choice",
            "follows Metal optimization" if sys.platform == "darwin" else "0",
            "Overlaps copying and computing in two halves of the staging buffer.", choices=("0", "1"), advanced=True),
    Setting("--stage-next", "Stage next layer", "choice", "0",
            "Copies the next layer's experts while one layer computes. Without the staging ring it gathers them in RAM "
            "first, which takes about twice the staging buffer of extra RAM.", choices=("0", "1"),
            advanced=True),
    Setting("--stage-read-mib", "Staging for long reads", "int", "2048 MB (0 = never)",
            "Staging size a long prompt read may borrow from the expert cache.", advanced=True),
)

section(
    "Reusing earlier prompts",
    Setting("--prompt-cache", "Conversation checkpoints", "int", "6",
            "Saved points in the conversation, about 150 MB of RAM each. When a client edits or regenerates the end "
            "of a chat, the model restarts from the nearest checkpoint instead of re-reading everything. 0 = only "
            "plain continuations reuse the prompt. With Radix, some Apple Silicon models default to 8 checkpoints.",
            "Leave unset. Raise it if your chat app often edits or regenerates earlier turns.", "default"),
    Setting("--prompt-cache-every", "Checkpoint spacing", "int", "every 2048 tokens (0 = only at the end)",
            "How often a checkpoint is saved while a long prompt is read. Some CUDA and Metal engines adjust "
            "the default to match the prompt batch size."),
    Setting("--conversation-cache-mib", "Parked conversations RAM", "text", "0 = off",
            "RAM for keeping other conversations ready, so switching between long chats (or between two apps) doesn't "
            "re-read them. \"auto\" = 40% of free RAM after loading, at most 8 GB.",
            "Off unless you switch between long chats often."),
    Setting("--conversation-cache-slots", "Parked conversations max", "int", "4",
            "Most conversations kept parked.", advanced=True),
    Setting("--conversation-cache-min-tokens", "Park only chats longer than", "int", "1024 tokens",
            "Shorter conversations are not parked.", advanced=True),
    Setting("--conversation-cache-min-free-mib", "Park only while RAM free", "int",
            lambda ctx: f"{max(512, ctx['ram_mib'] // 16)} MiB" if 0 < ctx.get("ram_mib", 0) < 32768
            and "scaled-free-ram" in (ctx.get("engine_flags") or ()) else "2560 MiB",
            "Parking stops when free RAM drops below this.", advanced=True),
    Setting("--checkpoint-dtype", "Checkpoint format", "choice", "f32",
            "Smaller formats reduce precision. bf16 halves the RAM for recurrent state.",
            "Keep f32 unless checkpoint RAM is limiting chat length.",
            choices=lambda ctx: ("f32", "bf16", "q8_0") if "checkpoint-q8" in (ctx.get("engine_flags") or ())
            else ("f32", "bf16"), advanced=True),
    Setting("--park-checkpoints", "Checkpoints per parked chat", "int", "0 = all",
            "Keep 2 to 64 per chat to save RAM. Shared prefixes are kept separately. "
            "The limit also applies when saving parked chats to disk.",
            "Keep all unless parked chats use too much RAM.", advanced=True),
    Setting("--radix-prefix", "Reuse branching prompts (Radix)", "choice",
            lambda ctx: ctx.get("STRATA_RADIX_PREFIX", "off"),
            "Save checkpoints where two prompts diverge and honor multiple Anthropic cache breakpoints. "
            "Requires conversation checkpoints for branch reuse.", choices=("on", "off")),
    Setting("--radix-fork-min", "Minimum new match for Radix", "int", "128 tokens",
            "With Radix enabled, save a branch checkpoint after this many additional matching tokens beyond "
            "the last checkpoint.", advanced=True),
    Setting("--shared-prefix-mib", "Shared prompt cache (MiB)", "int", "0 = off",
            "Reuse the start of prompts across requests, including parallel chats.",
            "Use when requests share a long system prompt or tool definitions."),
    Setting("--shared-prefix-dir", "Saved prompt folder", "text", "off",
            "Keep shared prompts across restarts. Use a private folder and set a positive shared prompt budget."),
    Setting("cfg:shared_prefix_bind", "Separate saved prompts by chat settings", "choice", "off",
            "With a saved prompt folder, auto separates cached prompts by chat template, thinking level, "
            "its position and whether thinking is kept. STRATA_POLY_SHARED_PREFIX_BIND takes precedence.",
            choices=("auto",), advanced=True),
    Setting("--conversation-cache-dir", "Overflow folder for parked chats", "text", "off",
            "When the parked chat RAM cache fills, save evicted chats to disk. Requires a RAM cache. "
            "Use a private folder. Files contain conversation data.", advanced=True),
    Setting("--conversation-cache-disk-dir", "Background chat cache folder", "text", "off",
            "Save conversations in the background. Use a private folder. Files contain conversation data. "
            "On supported engines, Save chat cache to disk also saves completed chats before you stop the model."),
    Setting("--conversation-cache-disk-mib", "Chat disk budget (MiB)", "int", "16384 background, 2048 overflow",
            "Limit disk space for cached conversations. Requires a chat cache folder."),
    Setting("--conversation-cache-disk-queue-mib", "Pending chat writes (MiB)", "int", "4096",
            "RAM limit for background writes waiting for disk.", advanced=True),
    Setting("--conversation-cache-disk-min-tokens", "Save chats to disk after", "int", "1024 tokens",
            "Skip background writes for shorter chats.", advanced=True),
    Setting("--conversation-cache-prefault-mib", "Preallocate write buffers (MiB)", "int", "0 = off",
            "Reserve RAM ahead of time for background chat writes.", advanced=True),
    Setting("--pinned-session", "Pinned system prompt", "text", "none",
            "A saved session whose start (a system prompt) stays loaded for the whole run, so any prompt that "
            "starts with it skips re-reading it.", advanced=True),
    Setting("--pin-dir", "Pinned prefixes folder", "text", "automatic",
            "Private folder for saved prompt starts. The server can also use the pins folder under its cache "
            "or an existing pins folder beside the config.", advanced=True),
    Setting("--pin-cache-mib", "Pinned prefixes RAM limit", "int", "0 = unlimited", "", advanced=True),
)

section(
    "Replies and thinking",
    Setting("cfg:reasoning_effort", "Default thinking level", "choice",
            lambda ctx: "low for Q2, otherwise 0.4" if ctx.get("arch") in INKLING else "high",
            lambda ctx: "Inkling 2 uses low (0.2) for Q2 and medium (0.4) for other sizes. Choose none for direct replies."
            if ctx.get("arch") in INKLING else
            "How much the model thinks before answering, for requests that don't name a level (a request's own level "
            "always wins). It reaches the model as a line in the prompt: models with thinking levels (Qwen4 and some "
            "others) have a prompt format that starts with \"Reasoning effort is set to high.\" (or low, xhigh), and "
            "were trained to think longer or shorter to match. It's a target, not a limit: the model may still think "
            "long at low, or skip thinking at high when a task looks simple. off works differently: the server closes "
            "the thinking block before the model starts, so it answers right away. For a hard limit, use the "
            "thinking token cap below.",
            lambda ctx: "" if ctx.get("arch") in INKLING else "Leave unset for normal thinking. Use off for direct replies.",
            lambda ctx: "" if ctx.get("arch") in INKLING else "default",
            choices=lambda ctx: ("none", "minimal", "low", "medium", "high", "xhigh", "max")
            if ctx.get("arch") in INKLING else ("off", "low", "high", "xhigh")),
    Setting("cfg:reasoning_budget_tokens", "Thinking token cap", "int", "no explicit cap",
            "Limit thinking before moving to the answer. A request can override this. Zero removes the explicit "
            "cap. The server can still shorten thinking to leave room for the answer."),
    Setting("cfg:answer_room", "Reserve room for the answer", "cbool", "on",
            "Without a thinking budget, end thinking early when the reply limit is at least 1,024 tokens or "
            "the context is running out. An explicit budget can still be trimmed.", advanced=True),
    Setting("cfg:preserve_thinking", "Keep earlier thinking", "cbool", "use the model template",
            lambda ctx: "On asks supported templates to keep reasoning from earlier turns, which can use more context. " +
            ("Off asks to discard earlier thinking. Qwen4 keeps it by default. A request can override this."
             if ctx.get("explicit_preserve") else "Off leaves the choice to the template."),
            advanced=True),
    Setting("cfg:thinking_max_codeblocks", "Code blocks during thinking", "int", "0 = unlimited",
            "End thinking after this many complete fenced code blocks and move on to the answer."),
    Setting("cfg:script_filter", "Writing system filter", "choice", "off",
            "Auto discourages unexpected writing systems based on the prompt. ban-cjk blocks Han characters and Hangul "
            "even when requested.", choices=("off", "auto", "ban-cjk")),
    Setting("cfg:degenerate_loop_guard", "Stop repetitive replies", "cbool", "on",
            "Stop generation if the reply gets stuck repeating itself.", advanced=True),
    Setting("cfg:reasoning_loop_recovery", "Repeated thinking", "choice", "off",
            "Stop the request, retry with a recovery instruction, or wrap up thinking and start the answer.",
            choices=("off", "stop", "recover", "wrap"), advanced=True),
    Setting("sampling:temperature", "Temperature", "float", "client decides, greedy with MTP if sampling is omitted",
            "Zero picks the most likely word. Positive values add randomness when a request omits temperature. "
            "For drafting with sampling, enable Leviathan on engines that support it.",
            "Leave unset for client control.", "default"),
    Setting("sampling:top_p", "Top P", "float", "client decides",
            "Only the most likely words that add up to this share are considered.",
            "Leave unset for client control.", "default"),
    Setting("sampling:top_k", "Top K", "int", "client decides",
            "Limit sampling to the K most likely tokens. The server normally maps 0 and values above 64 to 64.",
            "Leave unset for client control.", "default"),
    Setting("cfg:exact_top_k", "Pass through wider Top K values", "cbool", "server environment, otherwise off",
            "Send 0 and values above 64 directly to strata-poly. Split serving still limits the list to 64. "
            "By default STRATA_SERVE_EXACT_TOP_K takes priority over STRATA_POLY_FAST_TOPP.", advanced=True),
    Setting("sampling:min_p", "Min P", "float", "client decides",
            "Drops words less likely than this share of the top word.", "Leave unset for client control.", "default"),
    Setting("sampling:presence_penalty", "Presence penalty", "float", "client decides (engine: 0)",
            "Pushes the model away from words it already used.",
            "Leave unset for client control.", "default"),
    Setting("sampling:frequency_penalty", "Frequency penalty", "float", "client decides (engine: 0)",
            "Like presence penalty, scaled by how often a word was used."),
    Setting("sampling:repetition_penalty", "Repetition penalty", "float", "client decides (engine: 1 = off)",
            "llama.cpp-style repeat penalty.", "Leave unset for client control.", "default"),
    Setting("sampling:penalty_last_n", "Penalty window", "int", "client decides",
            "How many recent tokens the penalties look at.", advanced=True),
    Setting("sampling:seed", "Seed", "int", "random",
            "Positive whole number for repeatable sampled answers."),
    Setting("cfg:fit_max_tokens", "Shorten reply limit to fit", "cbool", "on",
            "If a request asks for more reply tokens than the context has left, shorten the limit instead of "
            "refusing (off = refuse like llama.cpp).", "On.", "default"),
    Setting("cfg:min_answer_tokens", "Minimum room for a reply", "int", "0 = 1024 or a quarter of a small context",
            "When the reply limit is omitted or shortened to fit, reject prompts leaving fewer tokens than this. "
            "This lets clients shorten the conversation before retrying.", advanced=True),
    Setting("cfg:drop_oldest", "Drop oldest turns when full", "cbool", "off",
            "When a conversation no longer fits, leave out its oldest turns (keeping the system prompt and last turn) "
            "instead of refusing."),
    Setting("cfg:truncate_middle", "Trim oversized prompts", "cbool", "off",
            "Cut the middle of a prompt that doesn't fit, keeping its start and end."),
    Setting("cfg:anthropic_thinking", "Thinking for Anthropic API", "choice", "model",
            "For Anthropic-style requests that don't ask for thinking: think as the model normally does, or not.",
            choices=("model", "on_request"), advanced=True),
    Setting("cfg:qwen4_same_prefix", "Reuse prompts across thinking modes", "cbool", "off unless enabled by the server environment",
            "Put the thinking level at the end so Qwen4 can reuse the same cached prompt across modes. "
            "Explicitly choosing start disables sharing. Newer servers ignore this setting.", advanced=True, models=QWEN4),
    Setting("cfg:effort_position", "Where thinking level goes", "choice", effort_default, effort_help,
            choices=lambda ctx: ("start",) if ctx.get("arch") in QWEN4 and ctx.get("fixed_qwen4_effort")
            else ("start", "end"), advanced=True),
    Setting("--eos-ids", "Stop tokens", "text", "the model's own",
            "Token ids that end a reply.", advanced=True),
)

section(
    "Server",
    Setting("--no-grammar", "Constrain structured replies (XGrammar)", "noflag", "on when available",
            "Let clients request JSON objects, schema-constrained replies and supported tool calls. Requires "
            "a usable vocabulary in the model. Without it, the server can prompt for JSON and check the result "
            "afterward. STRATA_POLY_GRAMMAR=0 disables constraints even when checked.", advanced=True),
    Setting("cfg:trace_events", "Trace engine activity", "cbool", lambda ctx: ctx.get("STRATA_TRACE_EVENTS", "off"),
            "Show timing events in the server monitor for troubleshooting. On Linux this also lets other "
            "processes with debugging permission attach to the engine.", advanced=True),
    Setting("cfg:port", "Port", "int", "8080",
            "Where the server listens: apps connect to http://127.0.0.1:PORT/v1. Change it only if another program "
            "uses the port, and then change the address in your chat apps too."),
    Setting("cfg:host", "Listen on", "choice", "127.0.0.1 (this machine only)",
            "127.0.0.1 = only this machine can connect. 0.0.0.0 = other devices on your network too, at "
            "http://<this machine's address>:PORT/v1. Set an API key below first, or anyone on the network can use the model.",
            "127.0.0.1, unless another device needs it.", "default", choices=("127.0.0.1", "0.0.0.0")),
    Setting("cfg:api_key", "API key", "text", "none (any key accepted)",
            "A password for the API: with one set, every request must carry it, as the header "
            "\"Authorization: Bearer KEY\" or \"x-api-key: KEY\". In your chat apps, put it in the provider's API key "
            "field. Pick any long random text. This manager sends it itself."),
    Setting("cfg:aliases", "Extra model names", "text", "none",
            "Other names the server answers to, comma separated (for clients that insist on a model name).",
            advanced=True),
    Setting("--batch", "Parallel requests", "int", "0 = one at a time",
            lambda ctx: "Inkling 2 accepts up to 15 batch slots on NVIDIA or Mac. Use fp16 or supported fp8, "
            "without an external drafter or split layers. Otherwise it answers one request at a time."
            if ctx.get("arch") in INKLING else
            "Answers up to N requests together (at most 16). Each takes its own conversation memory.",
            "Leave unset unless two apps often send requests at once.",
            "default"),
    Setting(INKLING_BELL, "GPU scheduling for parallel Inkling replies", "cbool", "off",
            "Experimental. The GPU schedules work for experts outside VRAM during parallel replies. "
            "Use one NVIDIA GPU or Apple Silicon, fp16 or supported fp8, no drafter, and no skipped or biased experts. "
            "On Mac, turn off expert deferral too. NVIDIA testing is still pending.", advanced=True, models=INKLING),
    Setting("--gpu-resident-slots", "Conversations kept on the GPU", "text", "auto",
            "For parallel requests, enter auto or 1 to the parallel request count plus one. "
            "Use 1 to keep only one conversation on the GPU.", advanced=True),
    Setting("--batch-mtp", "Draft parallel replies", "choice", "off",
            "With parallel requests and a draft layer, guess ahead for each reply. Auto checks how often experts "
            "are already in VRAM. On recent CUDA engines Qwen4 can use DFlash2 across requests on one GPU "
            "without BasinKV. Choosing on forces MTP instead.",
            "Try auto for concurrent requests on one GPU. Leave off for a single chat.",
            choices=("off", "on", "auto"), models=QWEN35 + QWEN4),
    Setting("--batch-mtp-cap", "Parallel draft limit", "int", "0 = automatic",
            "Most requests that can guess ahead in one step.", advanced=True, models=QWEN35 + QWEN4),
    Setting("--batch-mtp-max-seqs", "Auto drafting request limit", "int", "2",
            "Maximum active requests for automatic drafting with a partial cache (1 to 16).", advanced=True, models=QWEN35 + QWEN4),
    Setting("--batch-mtp-min-hit", "Auto drafting cache threshold", "float", "0.60",
            "Minimum fraction of expert lookups served from VRAM (0 to 1).", advanced=True, models=QWEN35 + QWEN4),
    Setting("cfg:max_active_decode", "Simultaneous writers", "text", "off",
            "Limit how many parallel chats write at once (1 to 1024). Auto limits this to two when experts do not all fit.",
            advanced=True),
    Setting("cfg:decode_quantum", "Tokens per turn", "int", "64",
            "With a writer limit, rotate after 8 to 4096 tokens. 0 waits for a complete reply.", advanced=True),
    Setting("cfg:idle_unload_s", "Unload when idle", "int", "never",
            "Frees the GPU after this many seconds without requests; the next request loads it again (about 10 s).",
            "Leave unset, or set it (for example 1800) if you use the GPU for other things like games.", "default"),
    Setting("cfg:lazy_load", "Load on first request", "cbool", "off",
            "Start the server without loading the model; the first request loads it."),
    Setting("cfg:switch_on_request", "Switch model by name", "cbool", "off",
            "List every installed model to clients and load whichever one a request names."),
    Setting("cfg:engine_silence_s", "Engine timeout", "int", "300 s (0 = wait forever)",
            "End a request when the engine says nothing for this long.", advanced=True),
    Setting("cfg:api_monitor", "Request monitor", "cbool", "off",
            "Keep the last 100 prompts and answers in memory for the /api-monitor page."),
    Setting("cfg:open_browser", "Open browser when ready", "cbool", "off", "", advanced=True),
)

section(
    "Looped Qwen4 (experimental)",
    Setting("--loop-adapter", "Loop adapter", "text", "none",
            "Path to a Looped Qwen4 add-on that runs the model's layers several times per token. Research feature.",
            advanced=True, models=QWEN4),
    Setting("--loop-passes", "Loop passes", "int", "the adapter's own", "", advanced=True, models=QWEN4),
    Setting("--loopcd-hidden", "LoopCD weight", "float", "0 = off", "", advanced=True, models=QWEN4 + INKLING),
    Setting("--loopcd-ref", "LoopCD reference", "choice", "first", "", choices=("first", "prev"), advanced=True,
            models=QWEN4),
)

section(
    "Answer-changing speedups (lower quality)",
    Setting("--attn-requant", "Compress Inkling attention weights", "choice", "file precision",
            "Repack attention weights at load. PolyStrata setup uses q5_k when the GPU cannot hold all experts. "
            "Choose off to keep the original precision.",
            choices=("off", "q5_k", "q6_k", "q5_0", "q4_0", "iq4_nl"), advanced=True, models=INKLING),
    Setting("--loop-bf16", "Smaller Inkling loop controllers", "choice", "off",
            "Use 16-bit loop controllers to reduce memory traffic. Setup enables this when the GPU cannot hold all experts.",
            advanced=True, models=INKLING),
    Setting("--tail-skip", "Skip low-ranked experts", "int", "0 = off",
            "Skips RAM-held experts that every token ranks low. Faster; answers change a little.",
            "Off unless you test answer quality.", "default"),
    Setting("--skip-weight", "Skip low-weight experts", "float", "0 = off",
            "Like the above, by weight instead of rank.", "Off.", "default"),
    Setting("--route-top", "Use only top experts", "int", "0 = all",
            "Uses only each token's top N experts.", "Off.", "default"),
    Setting("--cache-bias", "Prefer experts in VRAM", "float", "0 = off",
            "Makes experts already in VRAM more likely to be picked, so fewer run on the CPU. Faster; answers "
            "change.", "Off.", "default", models=QWEN35 + QWEN4 + INKLING),
    Setting("--dense-requant", "Compress Qwen4 dense weights", "choice", "off",
            "Compress weights at load to free VRAM. +head also compresses the output layer.",
            choices=tuple(q + suffix for suffix in ("", "+head") for q in ("q4_k", "q4_0", "q5_0", "q5_k", "iq4_nl")),
            advanced=True, models=QWEN4),
    Setting("--hc-fp8", "Compress Qwen4 connections", "flag", "off",
            "Use 8-bit Hyper-Connection weights on NVIDIA GPUs with compute capability 8.9 or newer.", advanced=True, models=QWEN4),
    Setting("--gpu-skip-weight", "Skip weak GPU experts", "float", "0 = off",
            "Skip GPU experts below this weight (0 to less than 1).", advanced=True),
    Setting("--gpu-skip-min", "Minimum GPU experts", "int", "2",
            "Keep at least this many experts when skipping by weight.", advanced=True),
    Setting("--gpu-route-top", "GPU expert limit", "int", "0 = all",
            "Keep only the highest ranked experts on the GPU.", advanced=True),
    Setting("--tail-renorm", "Rebalance remaining experts", "flag", "off",
            "Scale remaining experts to preserve their combined weight after skipping.", advanced=True),
    Setting("--prefill-skip-weight", "Skip weak prompt experts", "float", "inherit with prompt bias",
            "Skip low-weight experts outside VRAM during prompt reading (0 to less than 1, 0 disables).", advanced=True),
    Setting("--prefill-cache-bias", "Prefer GPU experts for prompts", "float", "0 = off",
            "Favor experts in VRAM for short additions to a chat (0 to 16).", advanced=True, models=QWEN35 + QWEN4),
    Setting("--prefill-cache-bias-max", "Prompt bias token limit", "int", "256",
            "Apply prompt bias up to this many unread tokens (32 to 1048576, 0 = unlimited).", advanced=True, models=QWEN35 + QWEN4),
    Setting("--cache-bias-from-rank", "Protect top experts", "int", "0",
            "Keep this many top choices independent of GPU and consensus preferences.", advanced=True, models=QWEN35 + QWEN4),
    Setting("--consensus-bias", "Prefer experts shared by requests", "float", "0 = off",
            "Favor experts another request already needs. Protect at least one top expert first.", advanced=True, models=QWEN35 + QWEN4),
    Setting("--defer-rank", "Expert deferral", "int", "-1 = off",
            "Overlaps CPU work with the next layer. Can break JSON and tool calls when VRAM is low.", "Off.", "default"),
)

SETUP_FLAGS = {"--model", "--expert-profile"}        # written by setup; shown, not edited
NOT_SHOWN = ("Use Other engine flags for multi-GPU and NUMA options, control vectors, model-specific overrides "
             "and flags missing from this list.")


# ---- llama.cpp: a short settings list; PolyStrata's flags and recommendations do not apply
LLAMA_SECTIONS = []


def llama_section(title, *settings):
    LLAMA_SECTIONS.append((title, list(settings)))


llama_section(
    "Context and GPU",
    Setting("--ctx-size", "Context size", "int", "8192 tokens",
            "The longest conversation the model can hold, in tokens. Larger contexts use more memory."),
    Setting("--gpu-layers", "GPU layers", "text", "auto",
            "Enter auto to let llama.cpp choose, all to request every layer on the GPU, or a whole number. "
            "Use 0 for CPU only. With all, the model may fail to load if GPU memory runs out."),
    Setting("--fit-target", "Free GPU memory (MiB)", "text", "1024",
            "Target free memory when fitting layers automatically. Studio adds space for a DFlash drafter. "
            "A comma-separated list sets exact per-GPU targets including the drafter."),
    Setting("--threads", "CPU threads", "int", "CPU default",
            "CPU threads used for generation. Leave blank to let llama.cpp choose."),
)

llama_section(
    "Prompt processing",
    Setting("--batch-size", "Batch size", "int", "2048",
            "Prompt tokens processed per batch. Larger batches can be faster but use more memory."),
    Setting("--ubatch-size", "Microbatch size", "int", "512",
            "Prompt tokens processed in one micro-batch. Keep it no larger than the batch size."),
    Setting("--flash-attn", "Flash attention", "choice", "auto",
            "Use flash attention to reduce memory use and speed up long contexts. auto lets llama.cpp decide.",
            choices=("auto", "on", "off")),
)

llama_section(
    "Speculative decoding",
    Setting("--spec-type", "Draft method", "text", "none",
            "Use DFlash to prepare a drafter or select a local file. Clear the method and file to turn it off."),
    Setting("--spec-draft-model", "External drafter", "text", "none",
            "A second GGUF that guesses tokens for the main model to verify. Requires additional memory."),
    Setting("--spec-draft-n-max", "Maximum draft tokens", "int", "3",
            "More guesses can increase throughput when enough of them are accepted."),
    Setting("--spec-draft-ngl", "Draft GPU layers", "text", "auto",
            "Enter 0 to keep the drafter on the CPU, a layer count, auto or all."),
)

llama_section(
    "Pictures",
    Setting("--mmproj", "Vision projector (mmproj)", "text", "none",
            "Optional path to a local multimodal projector (.gguf) file for picture input. "
            "No file is downloaded automatically."),
)

llama_section(
    "Server",
    Setting("cfg:port", "Port", "int", "8081",
            "Where the server listens on this machine: apps connect to http://127.0.0.1:PORT/v1. Change it only if "
            "another program uses the port, and then update your chat apps too."),
)
