# PolyStudio reference

Details behind the [README](../README.md).

## Models

In **My models**, choose a runtime under the model name. **Add runtime…** appears when another installed runtime passes a check on the selected GGUF files. When only one qualifies, the button names it. If a model is already running, choose **Switch runtime** to start it with your selection.

Studio checks the files with Strata’s import planner, PolyStrata’s setup and llama.cpp’s tokenizer. The tokenizer checks architecture and vocabulary. Loading the weights can still reveal an unsupported quantization. If your llama.cpp installation has no `llama-tokenize` beside `llama-server`, use **Import model…** to add it manually.

### Strata

Choose **Runtimes → Strata → Install** on Windows x64, Linux x64 or an Apple silicon Mac. Studio verifies the download and saves Strata Terminal for your account without changing your PATH. If you already have Terminal, Studio can detect it or you can select **⋯ → Use existing Terminal…**. On Intel Macs, use llama.cpp.

Strata checks your GPU and driver and automatically downloads the matching engine on first use. Import a supported GGUF or the main `.strata` file of a native pack. Keep the companion files alongside it.

Strata starts on `127.0.0.1:8082` with an 8,192-token context, one request at a time and pictures off. Change these settings and the draft method in **My models**. Strata requires at least 1,024 tokens and limits Qwen4 GGUF models to one request at a time.

Studio checks the model with Strata before switching servers and shows warnings and planned downloads. On Linux, Strata Terminal 0.2.35 used about 20 GiB beyond the two Qwen4 UD-IQ4_XS GGUF files on first start. You can cancel during setup. If the engine is already loading, Studio waits for it to start so it can stop just that instance.

Studio saves settings under `$XDG_CONFIG_HOME/polystudio/strata/` on Linux. Each launch writes a separate `polystudio-` preset in Strata Terminal. Removing the Studio configuration leaves the Strata preset and model files in place.

### llama.cpp

Use **Runtimes → llama.cpp → ⋯ → Choose llama-server…** if the executable is outside your PATH. Keep the libraries from the same release alongside the executable. You can also install and update llama.cpp from this page.

New llama.cpp configurations use `127.0.0.1:8081` by default. For vision models, select a matching local mmproj file under **Pictures**. Settings live under `$XDG_CONFIG_HOME/polystudio/llama.cpp/` on Linux, separate from the model files. If you have an older PolyStrata Studio installation, your PolyStrata settings, model order and benchmark history stay in place.

### Download models

Click a heading to collapse or expand a section. Studio remembers which sections you closed. Searching opens matching sections temporarily. Clear the search to restore your layout.

The **Strata catalog** comes from the installed Strata Terminal and includes native packs. Choose a size and click **Download with Strata**. Terminal installs the model and its companion files in its own data folder by default. It may also download an engine. Studio adds the build to **My models** without starting it. Stop any running Strata server before installing another build.

Studio hides Strata for known unsupported model types. An upload can still contain variants that Strata cannot run. Studio checks the exact files with Strata before adding a configuration. If the check fails, you can reuse the files with another runtime. **Fit** estimates memory use only.

The **PolyStrata catalog** lists that runtime’s setup options. Select its recommended size and choose **Why PolyStrata recommends this size** for the reasoning. For direct GGUF downloads, use the Hugging Face results. Changing the runtime there applies to all sizes of the selected upload.

- **Search** filters results and searches Hugging Face for GGUF files. Use llama.cpp for models outside PolyStrata's supported families. Availability on Hugging Face does not guarantee that the installed server can run a file. For PolyStrata, check custom files with **Check with PolyStrata** before downloading.
- **Sizes** are ordered by download size. Switching pages keeps the selected model, size and context. If a search hides the selected model, pick a visible result to enable installation again.
- **Download options** also lists the other complete GGUF variants in the linked Hugging Face repositories. Split files appear as one download. Custom variants have estimated RAM needs and may not run with PolyStrata, so check them first.
- **Reuse in PolyStrata** is for other PolyStrata installations.
- **The repository README** flows below the options on the same scrolling page. The repository link opens the original page, including its images.
- **Import model** adds a local `.gguf` or `.strata` file.

Downloads run side by side. Strata installs one catalog build at a time, and starting its server waits for setup to finish. Each download has its own progress row and Stop button at the bottom of the page (two rows show at a time, more scroll). Updates, engine switches, picture setup and benchmarks wait for downloads to finish. Stopping a download is safe. Starting it again continues where it stopped.

### Hugging Face uploads

PolyStudio groups complete sets of GGUF shards, checks downloaded files against available SHA-256 checksums and stores them under `community/<owner>--<repo>/` in the model folder.

The optional **Uncensored · Community uploads** list searches Hugging Face for variants of models in the PolyStrata catalog. Check the uploader and repository before downloading.

### My models

- Click a family heading to collapse or expand it. Drag the heading to move the whole family, even when collapsed.
- Drag a model within its family to reorder it. Dragging it over another family moves the outlined group. The orange line marks the drop position. Studio remembers the order and collapsed families.
- Configurations that use the same files share one row. Select a runtime to edit its settings, then choose **Switch runtime** to stop the running server and start the selected one. If a runtime has several configurations, choose one below the runtime selector. Removing one leaves the others intact.
- Right-click a model for start, stop, chat, folder, copying paths, choosing its configuration and removing it.

### Run models

The header shows the running model, runtime, status and API address. Selecting another configuration lets you edit it while the current server continues running. **Server log** shows server output. **Activity** shows downloads, runtime setup and updates.

On Linux, PolyStudio uses a systemd user service when available. It keeps the existing service name `polystrata` for PolyStrata and llama.cpp. Otherwise it starts a background process. Strata Terminal runs its own background server. The server can keep running after you close the app. PolyStudio can also detect a PolyStrata server started outside the app.

- **Model info:** name, architecture, size, experts, layers, quantization, the file's suggested sampling settings and its licence, read from the GGUF file.
- **Reading pictures:** In PolyStrata, for models that can read pictures, the **Reads pictures** switch turns it on or off. The first time, PolyStrata downloads the picture encoder and compiles the picture reader. After that it is instant for every model of that kind, fine-tunes such as uncensored versions included. For llama.cpp, select a matching local mmproj file under **Pictures** instead.
- **Moved model files:** if a model's files are no longer where its settings say, Studio searches the home folder and mounted drives and points the settings at the new place.

### Connect to apps

**Connect to apps** uses the running server on this computer. The dialog shows the target file before you add a provider. Studio saves a `.polystudio-….bak` copy beside an existing file. **Undo addition** works while the dialog is open, provided the file hasn’t changed. Existing providers and the default model are left alone.

- **OpenCode / OpenChamber** share the global OpenCode provider settings. Select **PolyStudio (port)** in OpenChamber’s model picker or in `/models` in OpenCode. On older OpenCode versions without gateway discovery, tick **List this model explicitly** before adding.
- **Hermes** uses `$HERMES_HOME/config.yaml` or `~/.hermes/config.yaml`. Choose the provider in `/model`. Automatic setup requires PyYAML on Linux.
- **Continue** gives you a model entry to append to `models` in `~/.continue/config.yaml`. For **Other apps**, choose OpenAI-compatible Chat Completions.

Add once per port. If the running model appears in `/v1/models`, OpenCode and Hermes can discover later model changes on that port. Refreshing the list can take several minutes. Otherwise Studio lists the current model explicitly. If a provider with that name already has different settings, review the entry under `providers` in the file shown.

For a protected server, set the environment variable shown in the dialog in the other app’s environment. Studio never puts the actual key in the provider entry or clipboard. **Test model** sends two short requests directly to the running server. It checks for a chat reply and a structured `ping` tool call without executing a tool. It doesn’t test the other app’s configuration.

### Local usage history

When Studio starts a server, it polls the local `/metrics` endpoint until that process exits. This continues after you close the window and includes requests from any client. On Linux the SQLite file is `$XDG_DATA_HOME/polystrata-studio/usage.db` (normally `~/.local/share/polystrata-studio/usage.db`). It sits beside benchmark history on all platforms. The reader saves no prompts, replies, keys or client identities.

Each `usage` row records changes since the previous reading, with a Unix timestamp, model, quantization and runtime. Sum `input + cached + output` for total tokens. Strata and PolyStrata include cache hits in the prompt count. llama.cpp reports them separately and can update the prompt and output at different times. All reported tokens count together, including warm-ups and work completed before cancellation. Tune uses separate temporary servers.

`seconds` measures inference. Where available, `joules` uses changes in the NVIDIA board energy counter during inference. Strata and PolyStrata report request times. For llama.cpp the reader estimates phase boundaries from cumulative timings and successive polls. If counter readings are unavailable, Studio estimates energy from sampled watts and duration. Without either source, the energy field stays NULL. Other work on the same GPU contributes to the readings. Studio takes a final reading before Stop. An abrupt server exit can lose the last changes.

## Settings

Each setting is explained, with its default and a recommendation where there is one, and is highlighted when changed.

- **Tune** compares the current settings (including unsaved edits) with alternatives on llama.cpp and strata-poly. It temporarily stops an idle Studio server and restarts it with its saved settings afterward. Each trial warms up, then generates 128 tokens on each of three short prompts. The highest median generation rate wins. Reasoning tokens count, so this measures generation speed, not time to the first visible word. Choose **Preview fastest** to review changes, then **Save** to keep them.
- **Qwen4 memory trials** compare 6, 8 and 10 GiB of expert RAM. On supported Linux and macOS engines, Tune also compares direct reads with the file cache at 8 GiB. It tests 768, 1024 and 1536 MiB of free VRAM with the same 8 GiB pool unless you set a model VRAM limit. Tune skips duplicate settings, skips new pools that would leave less than 4 GiB available, and leaves locked experts alone. Short trials can differ from long coding sessions.
- **DFlash** can download and verify a matching drafter for Muse Glimmer 1.5 30B on llama.cpp, or Qwen4 35B A3B and Inkling 2 Mini on PolyStrata. **Choose local drafter** accepts a matching GGUF on llama.cpp or safetensors on PolyStrata. Keep Qwen4’s drafter config.json beside its weights. Run **Tune** to compare with and without the external drafter. A drafter can slow generation if it pushes layers off the GPU.
- **Finding things.** Ctrl+F finds settings even in collapsed sections. Clearing the search restores the sections you had open. **Advanced** (PolyStrata only) shows internal tuning, sub-settings and troubleshooting switches. **Changed** shows values that differ from defaults, including saved values.
- **Saving.** Ctrl+S saves changes on My models. Restart a running model to use its new settings.
- **Presets.** Save and load JSON presets within the same runtime. Loading a preset previews its settings before you save them. On Linux, llama.cpp presets default to `~/.config/polystudio/llama.cpp/presets/` and existing PolyStrata presets remain in `~/.config/polystrata/presets/`. PolyStudio omits API keys and aliases. For llama.cpp it also leaves extra command-line flags out of presets.

### llama.cpp settings

Adjust context size, GPU layers, CPU threads, batch sizes, flash attention, a vision projector and the local port. Set **GPU layers** to `auto` to let llama.cpp choose, `all` to request every layer on the GPU, or a number to set the limit. Use **Other engine flags** for additional options supported by your installed server.

### PolyStrata settings and recommendations

PolyStudio shows options for the selected model and hardware. **Not recommended** lists differences from specific suggested values. The last setup values are shown separately for reference. Studio suggestions, PolyStrata guidance and Qwen4 model-card values have separate labels.

| Area | What it covers |
| --- | --- |
| Drafting and caching | On supported engines, enable Leviathan to draft replies above temperature zero, or use automatic drafting for parallel requests. For long chats, Qwen4 can keep a block cache on the GPU. |
| Memory limits | A VRAM budget per model. The engine keeps fewer experts on the GPU, but required allocations can exceed the budget. With BasinKV on CUDA or Metal, parallel chats can share a RAM pool. |
| Prompt reuse | Radix saves checkpoints where prompts diverge. Keep conversation checkpoints above zero. The optional q8_0 format saves RAM at the cost of precision. |
| Structured replies | Supported engines can constrain JSON and tool calls while generating a reply. Advanced settings let you disable XGrammar, trace engine activity in the monitor or reserve room for the final answer. |
| Inkling 2 | Parallel replies require fp16 or supported fp8, with no external drafter or layer split. Studio shows the attention and loop settings that setup uses on smaller cards. The experimental GPU scheduling switch is under Advanced on supported NVIDIA and Apple Silicon installs; leave it off for normal use. |

### Chat

**Open chat** talks to the running model, even if you have selected another one. Press Enter to send, Shift+Enter for another line, or **Stop** in the message box to interrupt a reply without stopping the model. **Add image** requires a model with picture support enabled.

Switching pages keeps the conversation. **Open in browser** starts a separate chat on this computer. Right-click a model for **Chat in browser** or the runtime’s own page (**Open PolyStrata monitor**, **Open Strata monitor** or **Open Llama Chat**). On Linux without PyQt6-WebEngine, **Open chat** uses your browser instead.

PolyStudio keeps each conversation in the page, not in a history file. Reloading the page clears it. Keep PolyStudio open: stopping or switching models or closing the app disconnects the chat, even if the server keeps running.

### Mistral Nano on PolyStrata

If a prompt runs out of GPU memory, reduce **Prompt batch size** or increase **VRAM left free**. Both settings depend on your hardware and what else is running. Studio leaves working values out of **Not recommended**.

On supported engines, **Conversation memory format** offers **q8_0** for longer chats. Alternatively, **BasinKV** moves part of the conversation to RAM and can miss details in long texts. Reset the memory format before enabling it. Nano uses fp16 for the part of BasinKV kept on the GPU.

### PolyStrata chat cache

To keep shared prompts across restarts, set **Shared prompt cache (MiB)** above zero and choose a private **Saved prompt folder**. On supported engines, set **Separate saved prompts by chat settings** to **auto** to keep separate disk caches when you change the chat template or the model's thinking settings. This is off by default. An explicit `STRATA_POLY_SHARED_PREFIX_BIND` environment setting takes precedence.

Choose a private background chat cache folder under **Reusing earlier prompts**, then save and restart. On supported engines, the sidebar button saves eligible completed chats for the running model and reports how many it skipped. It also works with a configured overflow folder.

> [!WARNING]
> The files contain conversation data and let the engine reuse earlier work. They are not readable chat transcripts. Use private folders.

## Create chat

Open **Create** to make an image from a description, or attach a screenshot and ask for a changed version. You do not need to choose a model or write a prompt. The local uncensored Qwen3-VL prompt writer turns your request into an image prompt, and the image model renders it.

Messages stay in the conversation. A follow-up without a new attachment edits the last result. Attach a new image to start from that instead. Each result is saved under `Pictures/PolyStudio/Create` with a matching JSON file containing the request, expanded prompt, dimensions and seed. Click the image path or **Open image** to view it outside Studio. **Open images** opens the folder. **New chat** starts fresh.

If the prompt writer or image model is missing, Studio starts its download in the background. The first setup still uses the one-time **Images → Image setup…** dialog for ComfyUI itself. You can switch to other Studio pages while an image is rendering.

Create uses Qwen Image 2.1 Turbo by default. When `chatrlabs-omni-lora-v0.2-bf16.safetensors` is installed in the `qwen` folder under `loras`, Create switches to the standard Qwen Image 2.1 model with the [ChatR Labs Omni v0.2 LoRA](https://huggingface.co/chatrlabs/Qwen-Image-2.1-Uncensored-Omni-LoRA-v0.1/tree/main/omni_v0.2) at strength 1.0, 35 steps and guidance 5. This gives more natural anatomy and closer prompt adherence at the cost of slower rendering. Check the LoRA’s Qwen research licence for commercial use.

## Local images

Open **Images → Image setup…**. The image engine is separate from the chat runtimes.

1. Choose **Find ComfyUI…** to search your home folder and common drive locations (local drives on Windows), or **Choose…** to browse to any folder containing ComfyUI’s `main.py`. Check the suggested Python executable. If the environment lives elsewhere, choose its Python manually, keeping the path inside the virtual environment even if it links to another Python.
   - Without an installation, choose **Install ComfyUI…**. Studio checks the source archive against a pinned checksum and installs dependencies in a private environment under `PolyStudio/ComfyUI` in your user data directory. This needs several GB and either `uv` or Python with `venv` and `pip`. Model downloads are separate.
2. Select the parent of `diffusion_models`, `text_encoders` and `vae`, or an empty folder. Save, then choose a model under **Images → Models**. **Download models → Image models…** jumps to the same list.
3. Use a recent ComfyUI with the built-in nodes for your models. Studio starts a loopback-only process with `--offline` and a temporary working directory. Only Studio’s bundled ForceEdit module is allowed as a custom node. **Release memory** stops the process. Studio also stops it after three idle minutes, when you start a chat model or when Studio closes.

If another app already runs the same ComfyUI installation, you can opt into sharing its port in **Image setup…**. The server must have been started with the absolute path to the same `main.py`, `--offline` and `--listen 127.0.0.1`. It must have access to the same model files. If the port is closed, Studio starts its own process. Other clients on a shared engine may see the prompts and images in its job history and temporary files. Studio cancels only its own job and leaves the shared process and its memory cache running.

### Models and comparisons

**Images** is the advanced workspace for model choices, masks, references and comparisons. **Models** lists supported releases offline, installed first. Filter by model, precision or publisher, for example `Qwen BF16`. Filtering keeps the current selection. **Select all** and **Clear** apply to visible, selectable models except MiniMax. Switch on a model to use it.

Click the download arrow and size to fetch only the missing files from Hugging Face. Studio creates the subfolders and checks each download. **Cancel** keeps partial files; click the remaining size to resume. You can generate with installed models during a download. Generation never triggers a download.

Right-click a row or use **⋯ → Model details…** for the release, publisher, filenames and licence link where applicable. Studio recognizes files by name and size. **Verify files** compares each component with the listed SHA-256 checksum. If a file differs, move it aside before downloading. **Move model weights to Trash…** asks for confirmation and keeps encoders, decoders, adapters and saved images. Finish or cancel work using that model before removing it.

FLUX.3 Klein and Ming 0.1 Design use INT8 ConvRot. Fibo 2.0 Dev, Fibo 2.0 Edit Turbo, Ming 0.2 Design and both Qwen Image 2.1 variants offer INT8 ConvRot and BF16. Select both to compare them with the same seed. BF16 uses larger weights and shares the encoder, decoder and LoRA folder with the corresponding INT8 version. FLUX and Fibo share a Qwen3-VL 4B encoder and FLUX.2 decoder. Each Ming version uses its own Ling W4A8 encoder. The two Qwens use a Qwen3-VL 8B encoder. Fibo Edit Turbo requires an image. MiniMax H3 Image uses pruned W4A8 weights and requires manual installation, separate selection and one-time licence confirmation. Check the [licence](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/blob/main/LICENSE) for the computer running inference.

**Canvas** sets output width and height in pixels for both new images and edits. **Auto** starts an edit near one megapixel. **Original** uses the source dimensions when they fit. Enter any size from 256 to 2048 per side, between 1:4 and 4:1. Larger canvases may exhaust GPU memory. If the aspect ratio changes, Studio previews a center crop and keeps the original file. The engine works in multiples of 32; Studio trims the extra edges to save the exact requested size. Comparison uses the same framing as the edit.

**Runs per model** makes 1–12 images on each selected model, one at a time. Leave **Seed** blank for a random start or enter a number to repeat a sequence. Each model starts at that same number and adds one per variation, wrapping to zero after 2147483647. Different models can interpret a seed differently.

Click the **steps** count next to a model to tune it. Each step refines the image. More steps take longer and may give no improvement. Qwen Image 2.1 Turbo has a fixed eight-step schedule. **Prompt guidance (CFG)** controls how strongly the sampler favors the prompt; higher settings can slow rendering and distort details. **Reset to defaults** restores the model’s starting values. **Save setup…** keeps tuning, size and run count with the prompt and reference.

The header tracks the current image and total count. With Qt WebSockets, Studio shows the current step, percentage and estimated time left in that stage. Decoding and saving follow. The times above results are individual measurements from submission to retrieval, including queueing and loading, excluding engine startup. Open a result to see its seed, steps and guidance.

**Write prompt** uses a local, uncensored Qwen3-VL 4B model (Heretic). Type an idea or attach an image. Review and edit the suggestion, then choose **Use prompt** or **Discard**. With an image and no prompt, the assistant suggests a remaster. The separate model means FLUX and Fibo keep their original prompt encoder.

**Negative prompt** applies to all selected models alongside any model-specific exclusions. It requires guidance above 1. Studio uses 2 for models set to 1 while the shared field has text, keeping the stored setting intact. For a comparison grid, choose guidance values above 1 yourself.

In the prompt, **Enter** generates and **Shift+Enter** adds a line. Each generation or saved setup gets a folder under `Pictures/PolyStudio/` with `run.json` (including the prompt and settings), `input.png` for edits and a PNG per completed image. Cancellation keeps finished images. Treat generation files as private: shared engines may also embed prompts in PNG metadata.

### Editing an image

- **Edit strength** starts at 100%, the model’s normal edit workflow. Lower values start from a partially noised copy of the input. Try 35–50% to refine a scene. Qwen Turbo’s fixed schedule requires 100%.
- **Paint mask…** marks the editable area in pink. Choose the canvas size before painting. Paint, erase, undo or invert the selection. **Select similar color** follows connected pixels using OpenCV. **Select object** uses SlimSAM on the CPU. Click again to add to the selection, or invert it to edit the background. With a keyboard, Tab to the canvas, move one pixel with the arrows or ten with Shift+Arrow, and press Space to apply the tool. Clear and apply to remove a mask. Studio saves `mask.png` and copies every unselected pixel from the framed input after sampling.
- **Extend edges** fits the full image inside a new aspect ratio. To extend a 4:3 screenshot, choose **16:9** (1280×720), enable **Extend edges**, and describe what continues beyond the frame. **Wide** is 1280×800 (16:10). Studio uses 100% strength to fill new space and preserves the center at the fitted size. Check the joins; a model can repeat objects or leave visible seams.
- **References…** adds up to three more pictures. The original is image 1. Try “Keep the camera and geometry of image 1, using the materials and lighting of image 2.” The additional pictures are saved with the run and center-cropped to the output proportions for the model. Multiple references can increase memory use.
- **Keep edges · ControlNet** in regular Qwen Image 2.1’s generation settings uses the Union model patch with a Canny outline of the input. Try strength 0.8; zero turns it off. This guides the layout and can still change individual pixels. Use a mask for strict protection.

The end of the **Models** list includes SlimSAM (39 MB), the Qwen ControlNet patch (7.55 GB, requires regular Qwen separately) and the prompt assistant’s encoder. Selection uses your ComfyUI Python environment: Pillow and OpenCV for similar colors, Pillow, PyTorch and Transformers with SAM support for objects. MiniMax is excluded from these tools and batch runs.

### Batches, comparisons and history

Drop or choose multiple images for separate runs with the same prompt, canvas, model settings and seed sequence. **Review…** lists dimensions and reasons for skipping files. You can remove queued files after the first one. Studio skips unreadable files, unsupported aspect ratios and, with **Extend edges**, images that already fit. Hover over the final skip count for details. Each processed input gets its own history entry and run directory. The viewer stays on the file you opened as the queue advances. A painted mask applies to a single file.

Press **Enter** or **Queue** during generation to add another prompt or batch. **Sessions** shows the running submission and the order of those waiting. **Cancel current** stops the rest of that submission, keeps completed images and starts the next one. Right-click a waiting session and choose **Remove from queue** to skip it. Closing Studio cancels all remaining work.

For **Compare settings…**, select one model and enter comma-separated values, for example `8, 12, 16` steps and `1, 2` guidance. With a LoRA selected you can also vary its strength. Studio renders 2–24 combinations with one seed, replacing the normal run count and paired baseline. Use **Edit grid** to change the values or **Clear grid** to return to regular runs. Changing model selection or tuning clears the grid. **Edit this image** keeps that result’s actual settings.

**Presets…** offers Faithful remaster, Photorealistic remake and HD texture upgrade when an image is attached. Named setups also appear here: apply their prompt, models, canvas, framing, seed and tuning to the current input. Clear any painted mask before applying an **Extend edges** setup. To reopen a setup with its original input, mask and references, use **Sessions → Saved setups**.

**Sessions** lists generations and saved setups, newest first. Right-click a session and choose **Move to group → New group…**. Use **All groups** to filter the list. New runs and setups inherit the selected group, or the starting session’s group when viewing all groups. **Rename…** changes the displayed name without moving the folder. **Delete from disk…** permanently removes that session’s generated images, upscales, saved input copies and settings after confirmation. Other sessions and original files outside the folder are kept.

Choose **Favorite** in the result viewer. The **Favorites** filter shows runs containing starred results. **Previous** returns to the parent result of an edit. **Branches…** shows a thumbnail tree of saved results; open one and use **Edit this image** to try another direction. Keep run folders together with their original names for these links to work.

### Image adapters

Click the model’s step count (or **ControlNet…** if enabled). A LoRA modifies the model’s style or editing behavior. Choose one adapter per model, set its strength, then click **Apply**. **Also generate without this LoRA** adds one base image per variation, keeping the seed, prompt and settings the same. Click either result for a direct comparison. The top-left selector also lets you compare with the original or another model. **Also avoid for this model** adds a model-specific negative prompt and requires guidance above 1.

**Open LoRA folder** opens `loras/<model key>` under your image models folder. Put a compatible model-only ComfyUI `.safetensors` adapter there and click **Refresh**. Studio lists files by folder; it cannot tell whether an arbitrary file has the correct weights. Check the exact model and version. A missing adapter blocks regeneration until you restore it or choose **Off**. Weights are separate from Studio.

- [ForceEdit for FLUX.3 Klein](https://huggingface.co/ming0531/ForceEdit-flux-3-image-klein) and [ForceEdit for Fibo Edit Turbo](https://huggingface.co/ming0531/ForceEdit-Fibo-2.0-edit-turbo) target successive edits. Start at strength 1 with an image and the default steps (16 and 4 respectively). The original Diffusers files require conversion to native ComfyUI projection names and combined attention matrices. Studio recognizes the converted files as `flux/ForceEdit-flux-3-image-klein.safetensors` and `edit/ForceEdit-Fibo-2.0-edit-turbo.safetensors` under `loras/`.
- [Fibo Dev Anime](https://huggingface.co/axiomofmind/Fibo-2.0-anime-lora) uses the ComfyUI file at strength 0.7. Example: `{"short_description":"A red sailboat on a quiet lake at twilight","style_medium":"fibo_seinen_style, detailed anime illustration"}`. Non-commercial under the linked Fibo terms; check BRIA’s terms before commercial use.
- [Qwen Image 2.1 Camera Angles](https://huggingface.co/gribbliest/qwen-image-2.1-qma-camera-angles) uses regular Qwen, a reference image and a prompt such as `<qma> front-left quarter view low-angle shot close-up`. The author recommends strength 1, 30 steps and guidance 3.

### ForceEdit sequences

Selecting **ForceEdit** enables **Protect unchanged areas across edits** in Studio’s private engine. Open a result and choose **Edit this image** to continue. Each variation has its own reference. Changing the model or canvas size, or adding a PNG directly, starts a new sequence. A large change such as relighting the whole scene can reset the reference automatically.

Uncheck protection to use the LoRA alone, including on a shared engine. Protection requires a single reference at 100% strength without a mask or extended edges. Older saved setups retain their LoRA-only settings. **Also generate without this LoRA** gives a baseline with both the adapter and protection off.

Studio uses the [ForceEdit fast preset](https://github.com/ming053l/ForceEdit/tree/1550ff24faa9a8536a7faddcaa7ea89b6e11117a/forceedit) with pixel passing. It blends the reference into the model input, estimates changed areas during the last two sampling steps and updates the reference after decoding. The mask is automatic and can miss subtle edits. Keep the `.safetensors` files next to their PNGs in each run folder: they contain image data used to resume or repeat a sequence after releasing GPU memory.

### Upscaling a result

**Creative upscale…** prepares a new branch at up to 2× the size (maximum 2048 pixels per side), with a detail prompt and 35% edit strength. Adjust the setup before generating. This uses the image model and can change details. ForceEdit protection is off for this pass. For Qwen Turbo results, Studio selects regular Qwen if installed, otherwise FLUX when available.

**Upscale 4×** in the image viewer uses [Real-ESRGAN x4plus](https://huggingface.co/Comfy-Org/Real-ESRGAN/tree/5fd49b7b278836f48af63ecd314d0f98ab336105). It requires `upscale_models/RealESRGAN_x4plus.safetensors` in the configured models folder. The upscaler processes the saved PNG in tiles. It estimates finer detail and may change textures. The `-4x.png` copy has four times the width and height. **View 4×** opens it in your system image viewer.

## Benchmark a model

Open **Benchmarks** and pick a model and runtime from the dropdown. Choose **Short** (about 512 prompt tokens), **Long** (about 8,192), or **Both**. Open **Options** to adjust prompt sizes, output limit and runs, or add a benchmark name and a short note.

1. Click **Start and benchmark** to load the model and run the test. If a different model is running, **Switch and benchmark** stops it first. If your model is ready, click **Run benchmark**.
2. Studio warms up once, then runs each selected size three times by default. Each prompt asks for a report from field notes and starts with a fresh project ID so the previous prompt isn't reused. The model's context setting stays unchanged.
3. The model stays loaded after the test. Leave other chats idle for comparable results.

**Reading the numbers**

| Column | Meaning |
| --- | --- |
| Prefill | The engine's rate for reading the prompt, in tokens per second. |
| Generation | The engine's rate for writing the reply, in tokens per second. |
| Overall | Newly read prompt tokens plus output tokens, divided by the full request time. |
| Total | All prompt and output tokens, including any cached input. |

Expand a summary to see the individual runs behind each median.

**History**

- Studio saves each completed run and every name or note edit locally, even if you cancel the remaining runs. History reopens newest first. New benchmarks record the runtime, reported build, model filename, quantization when identifiable and loaded context length.
- To change a name or note later, select the benchmark and click **Edit name and note…**. Expand a context and select a run to annotate just that repetition.
- **Copy results** copies the full history, including names and notes.
- Select any row and click **Delete benchmark…** to permanently remove that benchmark with all its runs and notes. Finish or cancel an active benchmark before deleting it.
- On Linux the files are in `$XDG_DATA_HOME/polystrata-studio/benchmarks/` (normally `~/.local/share/polystrata-studio/benchmarks/`).

## Finding PolyStrata

Studio can download its own copy of PolyStrata from GitHub on demand. It clones the repository into a folder you pick, then runs PolyStrata's own setup check, which also prepares its Python environment. If git or Python's venv module is missing, the app shows the command that installs it on your distro.

To switch installations, stop the server and open **Runtimes** in the sidebar: pick an installation, browse for an existing checkout or install a Studio-managed copy. Each has its own engine, Python environment and model settings.

PolyStudio reuses existing model folders. New installations without an existing location default to `~/PolyStudio/models/`. Under **Download models → Reuse in PolyStrata**, pick a GGUF from the other installation to create local settings without copying or downloading the model. Studio shows this menu when it finds complete GGUFs you haven't added yet. Leave the files in place so both installations can use them.

At startup, Studio checks these locations in order:

1. `$POLYSTRATA_DIR`, if set
2. The last selected installation, then the last existing checkout
3. PolyStrata's own list of installs (`~/.config/polystrata/settings.json`, on Windows `%APPDATA%\PolyStrata\settings.json`)
4. `~/PolyStrata`, `~/polystrata`, `~/models/PolyStrata` and `~/.local/share/PolyStrata`
5. The Studio-managed copy

If none is found, Studio opens without PolyStrata. You can add it later under **Runtimes**.

## Updates

Open **Runtimes** to see **Updates** first, followed by **Installed** and **More runtimes**. Empty groups stay hidden. **Check for updates** refreshes all three runtimes without installing anything.

Start individual updates side by side, or choose **Update all…** when at least two installed runtimes have updates. Review the warnings and choose the llama.cpp build, if included, before any updates start. New installs and retries stay separate. You can generate or upscale images during updates, start updates during image generation, and use models on runtimes that aren’t updating.

Use **⋯ → Installation details** to see versions and paths. The same menu lets you choose an existing installation. If a check fails, choose **Retry check** on that runtime. When GitHub limits checks, the button shows the local time you can retry.

Choose **See changes** beside an available update to see incoming PolyStrata commit titles or recent llama.cpp release titles up to the selected build. The llama.cpp preview uses the six most recent GitHub releases plus the tested build when available, so older changes may be missing.

- **Strata** checks its signed release feed. Choose **Update** to update Terminal and installed engines together.
- **llama.cpp** shows the selected build. Find the latest GitHub nightly under **Installation details**. While packages are uploading, Studio offers the newest available update for your platform and detected backend. When both are available as upgrades or new installs, the tested build is selected by default. Choose **Untested nightly** to try a newer build. Studio warns before downloading an untested build. Stop the server, choose **Update…** and confirm the build for your hardware. For CUDA builds, the download size includes the matching runtime libraries when supplied by llama.cpp. Studio checks the downloads and starts the new executable to verify its version before selecting it. The previous installation stays in place. Use **⋯ → Choose llama-server…** to switch back or use a custom build.
- **PolyStrata** shows the branch and incoming commit count or the release tags. **Installation details** includes the engine version when available. Studio checks the selected branch for new commits or a fixed release tag for a newer stable tag. **Update…** runs setup for the installation shown. Studio warns when compatibility is unverified and asks before stopping a running PolyStrata model.

Click the **PolyStudio version** at the bottom of the sidebar to check for app updates. PolyStudio checks GitHub for stable releases at startup and once an hour. Read the release notes under the available version, then choose **Update PolyStudio** to download the matching package. Studio verifies its size and SHA-256 checksum against GitHub and asks before installing and restarting. If you decline, Studio discards the download. Packaged installs use public downloads and require no Git installation or GitHub account. Version 0.1.0 needs one manual upgrade.

In a Git checkout, **Releases** updates the current branch to the published tag. Choose **Git commits** under **Update source** to follow the branch’s upstream instead. Both use fast-forward only. Studio offers to restart if the app code changed.

### Checking runtime compatibility before a release

1. Review upstream changes to launch flags, model support, server endpoints and defaults. Keep the previous runtime available for comparison.
2. Run `python3 -m unittest -q test_studio`. Use a separate installation and a disposable profile for the candidate version. Check model loading, reported context, text generation and stopping the server. Exercise vision, runtime switching and benchmarks on supported models.
3. Record the exact build, platform, backend and checks that passed in the release notes. In `updates.py`, set `TESTED_LLAMA` and `LLAMA_TEST_SCOPE` for llama.cpp, or `TESTED_POLY` to the full upstream commit or stable tag for PolyStrata. Leave unverified versions unmarked.
4. Check **Runtimes** with an older install and a newer nightly. Verify the default selection, warning and ability to switch back before publishing.

## Internals

For Strata, Studio runs `strata launch --plan` before `strata launch --no-tui`. It reads `strata runtime status` and stops only the instance it started with `strata runtime stop --if-instance-id`.

For llama.cpp, PolyStudio starts `llama-server` with the selected GGUF and a local address. It uses `/health`, `/props` and `/slots` to identify the running model, check its loaded context and show activity.

<details>
<summary><b>How Studio talks to PolyStrata</b></summary>

<br>

For PolyStrata profiles, Studio uses the following resources.

- `setup.sh` (with `--output jsonl` for installs), on Windows `START-HERE.bat` and then `terminal\setup.py` with PolyStrata's own Python;
- the model catalog of PolyStrata's MCP server (`terminal/tools/strata_mcp.py`), and setup's own tables for each model's links;
- `terminal/tools/strata_inspect.py` to check a Hugging Face model;
- the run configs in `terminal/strata-*.json`;
- the server's `/health`, `/status` and `/metrics` endpoints, plus `POST /v1/cache/flush` when you save the cache;
- `POST /v1/messages/count_tokens` to size benchmark prompts and `POST /v1/chat/completions` for per-request usage and timings.

Studio reads engine flags and server settings from the model's run config. It checks `args` against `args_written` so edits made since setup take precedence over older `user_args`. Studio records engine overrides in `user_args` and keeps server settings in their own fields.

</details>

<details>
<summary><b>Files</b></summary>

<br>

| File | What it is |
| --- | --- |
| `polystrata.py` | PolyStrata configuration, settings and server command |
| `strata.py` | Strata Terminal discovery, launch checks and server control |
| `profiles.py` | Studio profiles shared by the standalone runtimes |
| `llamacpp.py` | llama-server discovery and local configurations |
| `model_files.py` | GGUF files and shards shared across configurations |
| `manager.py` | the main window: models, run controls, settings, logs |
| `benchmark.py` | prompt sizing, speed measurements and benchmark results |
| `connections.py` | app setup, provider registration and local connection tests |
| `tuning.py` | temporary trial servers and settings comparisons |
| `schema.py` | PolyStrata and llama.cpp settings and recommendations |
| `installer.py` | model discovery, downloads and PolyStrata installation |
| `look.py` | the shared theme, icons, artwork and model lists |
| `install.sh` | adds the app to the app menu |

For testing, `POLYSTRATA_UNIT` changes the systemd unit name the app uses (default `polystrata`). Set it so that tests never stop a model you are using.

</details>

<details>
<summary><b>PolyStrata recommendation sources</b></summary>

<br>

- [Qwen4 cache formats](https://github.com/simplexai-labs/PolyStrata/blob/5a39517351373ec01d7db772089bea0608e41509/engine/src/poly/engine.cpp#L5655-L5676) include `nvfp4` on NVIDIA SM80+ and on Apple Silicon when the installed engine advertises Metal support.
- The installed engine's `--help` gives flag defaults and recommends protecting two top experts when applying routing bias. The last setup choices come from `args_written` in the selected model's config.
- The [engine's block cache calculation](https://github.com/simplexai-labs/PolyStrata/blob/bb3381bda362cfac82dd15ae5ff791f95672f9ce/engine/src/poly/main.cpp#L7760-L7774) and [context check](https://github.com/simplexai-labs/PolyStrata/blob/bb3381bda362cfac82dd15ae5ff791f95672f9ce/engine/src/poly/engine.cpp#L8751-L8760) explain when Qwen4 leaves the cache off. With 4,096 blocks, the context must exceed 22,528 tokens.
- [PolyStrata's Qwen4 guide](https://github.com/simplexai-labs/PolyStrata/blob/bb3381bda362cfac82dd15ae5ff791f95672f9ce/docs/models/qwen4.md) covers Swift GSQ-RCO downloads, model-card sampling, when to switch from DFlash2 to embedded MTP and the choice between BasinKV and the block cache. [The Mac guide](https://github.com/simplexai-labs/PolyStrata/blob/bb3381bda362cfac82dd15ae5ff791f95672f9ce/docs/MAC.md#partial-cache-strata-poly-decode-controls) covers snapshot precision with a partial cache.
- [PolyStrata's Inkling 2 guide](https://github.com/simplexai-labs/PolyStrata/blob/bb3381bda362cfac82dd15ae5ff791f95672f9ce/docs/models/inkling.md) covers GPU scheduling and small cards. [The engine](https://github.com/simplexai-labs/PolyStrata/blob/bb3381bda362cfac82dd15ae5ff791f95672f9ce/engine/src/poly/inkling2.cpp#L140-L168) limits Inkling to 15 batch slots and falls back to one request at a time with q8_0 or q4_0.
- The [engine's memory budget](https://github.com/simplexai-labs/PolyStrata/blob/bb3381bda362cfac82dd15ae5ff791f95672f9ce/engine/src/poly/engine.cpp#L5667-L5685) explains what the VRAM limit can cover. The [checkpoint logic](https://github.com/simplexai-labs/PolyStrata/blob/bb3381bda362cfac82dd15ae5ff791f95672f9ce/engine/src/poly/conversations.hpp#L2860-L2867) shows when Radix saves a branch.
- PolyStrata's [effort placement](https://github.com/simplexai-labs/PolyStrata/blob/de199322e3e839c69090258c755aca1f477e6943/terminal/serve/server.py#L12042-L12051) puts Qwen4's thinking level at the start. [Saved prompt matching](https://github.com/simplexai-labs/PolyStrata/blob/de199322e3e839c69090258c755aca1f477e6943/terminal/serve/server.py#L12927-L13006) uses the configured defaults and chat template.
- [Nano's memory formats](https://github.com/simplexai-labs/PolyStrata/blob/de199322e3e839c69090258c755aca1f477e6943/engine/src/poly/nemochonk.cpp#L325-L340) and [BasinKV restrictions](https://github.com/simplexai-labs/PolyStrata/blob/de199322e3e839c69090258c755aca1f477e6943/engine/src/poly/engine.cpp#L11820-L11863) determine the available choices.
- Studio's own suggestions are in `schema.py` and `Manager.update_recommendations`. These include the general preference for q8_0 and the optional Qwen4 draft word list and 4-bit draft head.

</details>
