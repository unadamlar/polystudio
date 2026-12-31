# PolyStudio

PolyStudio is a desktop app for running and benchmarking local models. Use [llama.cpp](https://github.com/ggml-org/llama.cpp), [PolyStrata](https://github.com/simplexai-labs/PolyStrata) or [Strata](https://github.com/Niko1221/Strata). Compare runtimes on the same GGUF files with separate settings for each.

![Qwen3 running in PolyStudio with model details and llama.cpp settings](screenshots/main.png)

## Install

[Download the latest release](https://github.com/unadamlar/polystudio/releases/latest) for your computer.

| Platform | What to do |
| --- | --- |
| Windows x64 | Run `PolyStudio-Windows-x64-Setup.exe`, then open PolyStudio from the Start menu. |
| macOS | Unzip the Apple Silicon or Intel build and drag `PolyStudio.app` to Applications. |
| Linux | Extract `PolyStudio-Linux.tar.gz` where you want to keep it. Open the `PolyStudio` folder in a terminal and run `sh install.sh` to add it to your app menu. |

Windows and macOS builds include Python and the app dependencies. Both are unsigned. The Mac app is also not notarized. On Linux, the installer checks for PyQt6 and psutil and shows how to install anything missing.

## Run your first model

1. Open **Runtimes** and set up one runtime.
   - **llama.cpp** — Choose **Install…** and pick a build for your hardware. In PolyStudio 0.1.0, extract a [llama.cpp build](https://github.com/ggml-org/llama.cpp/releases) first. Use **⋯ → Choose llama-server…** to select an existing executable. PolyStudio also looks on your `PATH`.
   - **PolyStrata** — Choose **Install…** or use **⋯ → Choose PolyStrata folder…** for an existing installation. Its catalog recommends model sizes based on your hardware.
   - **Strata** — Choose **Install** on Windows x64, Linux x64 or an Apple silicon Mac. Studio detects your hardware. Strata downloads the matching engine when you start your first model.
2. Open **Download models** to search Hugging Face and choose a size. Already have a model? Use **Import model…** for a GGUF or a native `.strata` pack. For split GGUFs, select the first file.
3. In **My models**, select the model and click **Start**. Once the server is ready, click **Open chat** to chat in PolyStudio. Choose **Open in browser** for a separate conversation. Without Qt WebEngine, chat opens directly in your browser.

Use **Stop** when you’re done. Closing the window can leave the model running.

## Create and edit images

Open **Create** and describe what you want in plain language, or attach a screenshot and say how it should change. Attach a new screenshot to replace the current source; follow-up messages reuse the last result. Generated images are saved under `Pictures/PolyStudio/Create` with their prompts. **Shift+Enter** adds a new line. **Send** turns into **Stop** while an image is being made. [Create chat and local images](docs/reference.md#create-chat)

**Images** is the advanced workspace. Open **Images → Image setup…** to find [ComfyUI](https://github.com/Comfy-Org/ComfyUI), choose paths manually or install a separate copy. Studio starts it in the background when needed. Under **Models**, switch on installed models or click a download size to fetch missing files. Use **⋯** for details, verification and removal. [Setup and supported models](docs/reference.md#local-images)

Type a prompt and press **Enter** to generate. **Shift+Enter** adds a new line. To edit, drop an image into the page or paste one into the prompt box, then describe what should change. Pick a **Canvas** preset or type the width and height in pixels. Check the crop in the preview.

While images render, browse **Sessions**, edit a result or press **Enter** again to queue another prompt. Studio runs submissions in order with the settings you chose for each. **Cancel current** skips to the next submission. Right-click a waiting session to **Remove from queue**.

**Write prompt** turns a rough description into a detailed image prompt locally, with or without a reference image. Edit the suggestion and choose **Use prompt** or **Discard**. The **Negative prompt** field tells all selected models what to avoid.

**Paint mask…** limits changes to a selection. **Extend edges** fills the extra space on a wider or taller canvas. **Edit strength** controls how far the model can move from the source. Try **Presets…** for remaster settings. [Selection, ControlNet and references](docs/reference.md#editing-an-image)

Drop several files for a batch. To guide a single edit with other pictures, use **References…** instead. **Compare settings…** makes a grid using the same seed. Mark a result as a **Favorite**, or open **Branches…** to continue from an earlier version.

Select several models to compare them. **Runs per model** makes variations using the same sequence of seeds across models. Two models and three runs produce six images. **Select all** skips MiniMax. Click a model’s **steps** count to change how many times it refines the image, adjust prompt guidance or reset its defaults.

Click a model’s step count to select a local style or editing adapter. Adjust its strength and enable **Also generate without this LoRA** to compare it against the same seed. [Adapter setup and examples](docs/reference.md#image-adapters)

If the canvas would crop your reference, **Fit full image** adjusts the dimensions to keep the whole scene. Click a result to compare it with the original or choose another result at the top left. Hold **Space** for the comparison image, or choose **Slider** to drag a divider. Scroll to zoom, drag to pan and use the arrow keys to switch results. **Edit this image** starts one edit with that result’s size, model, tuning and seed.

For a series of edits with FLUX.3 Klein or Fibo Edit Turbo, select **ForceEdit** under **steps · LoRA…** and leave **Protect unchanged areas across edits** checked. Use **Edit this image** on the result you want to continue, keeping the same model and size. You can also continue from history.

**Creative upscale…** prepares a larger, low-strength edit that can invent new details. Review the prompt and choose **Generate**. **Upscale 4×** uses Real-ESRGAN to save a separate PNG without running the prompt again. Use **View 4×** to open the larger copy.

**Sessions** lists automatically saved generations and named starting points from **Save setup…**. Filter by type, favorites or group. Right-click a session to rename it, move it to a group, open its folder or permanently delete it and its local images.

## Use a model in another app

Start a model, then choose **Connect to apps** beside **Open chat**. Select **Add to OpenCode** (also used by OpenChamber) or **Add to Hermes**. Pick **PolyStudio** in the other app’s model picker. Studio leaves your default model alone.

Use **Continue** or **Other apps** for copyable settings. **Test model** checks chat and a sample tool call locally. [Setup details and troubleshooting](docs/reference.md#connect-to-apps)

## Compare performance

In **Benchmarks**, choose a model and runtime, then run **Short**, **Long** or **Both**. PolyStudio warms up the model and reports median prompt processing and generation speeds across three runs by default.

To compare runtimes, add another runtime under **My models**. Run the same benchmark with the same context length and compare the results in your local history.

![Benchmark results for short and long prompts with three runs each](screenshots/benchmarks.png)

## Updates

PolyStudio checks GitHub for new releases at startup and once an hour. Click the PolyStudio version at the bottom of the sidebar to read release notes, check for updates or update and restart the app. Check for and install updates to llama.cpp, PolyStrata and Strata under **Runtimes**. If you have 0.1.0, install the next release manually once to get the updater.

## Run from source

With Python 3.10 or later, run these commands from the repository folder in a virtual environment. On Windows, use `python` in place of `python3`.

```sh
python3 -m pip install PyQt6 PyQt6-WebEngine psutil PyYAML
python3 manager.py
```

Git checkouts can also select **Git commits** as the update source.

PolyStudio is an independent project.

[Settings and updates](docs/reference.md) · [Benchmark guide](docs/reference.md#benchmark-a-model) · [Report a PolyStudio issue](https://github.com/unadamlar/polystudio/issues)
