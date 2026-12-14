# Multimodal Embeddings, Image, Video, Vision & Voice

This manual covers multimodal embedding models and the `image`, `video`, `vision`, and `voice` media pipelines in `Glacier.Inference`.

## 1. Multimodal Embeddings (`EmbeddingGemma2Model`)

Encoder-only embedding models (`gemma-embedding2`) run through `Glacier.Inference.Embedding.EmbeddingGemma2Model` rather than `InferenceSession`:

```csharp
using Glacier.Inference.Embedding;
using Glacier.Inference.Gguf;

using var model = EmbeddingGemma2Model.Load("models/embeddinggemma-2-Q8_0.gguf", new EmbeddingGemma2Options());
float[] textEmbedding = model.Embed("Semantic search query", dimensions: 768); // Matryoshka: 768, 512, 256, 128

// Attach multimodal projector weights for image, video, or 16 kHz mono audio inputs
model.AttachMultimodalProjector("models/mmproj-embeddinggemma-2-Q8_0.gguf");
float[] imageEmbedding = model.EmbedImage(rgbBytes, width, height);
float[] videoEmbedding = model.EmbedVideo(framesRgb, width, height);
float[] audioEmbedding = model.EmbedAudio(pcm16kSamples);
```

- Check GGUF compatibility with `EmbeddingGemma2Model.IsSupported(gguf)`.
- Choose the target backend via `EmbeddingDevice` (`Auto`, `Cpu`, `D3D12`, `Vulkan`) and inspect raw states or avoid allocations via `ForwardHidden` and span-writing `Embed(text, Span<float>)`.
- In `v1.15.0`, `Gemma4ImagePreprocessor`, `Gemma4VisionTower`, `Gemma4AudioPreprocessor`, and `Gemma4AudioTower` execute with portable `Vector512`/`Vector256`/`Vector128` SIMD and cache-blocked `QuantKernels.SgemmNT` across both `net10.0` and `net10.0-android` (`7.77x` faster audio subsampling, `4.02x` faster 16 kHz Log-Mel extraction, `1.78x` faster bicubic resize, and `0.999942` vision / `0.988144` audio cosine parity against Hugging Face golden vectors).

## 2. Image Generation (`glacier-ai image`, FLUX.1 DiT + VAE)

```bash
glacier-ai image demo --out "crystal_fortress.png"
glacier-ai image info "models/flux1-schnell-Q4_K_S.gguf"
glacier-ai image generate "A cybernetic dragon on a mountain peak" -w 1024 -h 1024 --steps 4 --seed 42 -o dragon.png
```

| Flag | Default | Description |
| :--- | :--- | :--- |
| `-m, --model` | Auto-detected in `models/` | FLUX/SD DiT GGUF file |
| `--vae` | `models/ae.safetensors` | VAE decoder (`.safetensors` or `.gguf`) |
| `--clip` | `models/clip_l.safetensors` | CLIP-L text encoder |
| `--t5` | `models/t5xxl.gguf` | T5-XXL text encoder |
| `-w, --width` / `-h, --height` | `512` / `512` | Output pixels (multiples of 16; `1024x1024` uses tiled VAE decoding) |
| `-s, --steps` | `4` | Flow-matching Euler ODE steps |
| `--seed` | Random | PRNG seed for reproducible noise latents |
| `-o, --out` | `generated.png` | Output PNG or BMP path |

## 3. Video Generation (`glacier-ai video`, Wan 2.1 3D DiT)

```bash
glacier-ai video generate "Glacier fjords under aurora borealis" --width 832 --height 480 --steps 25 --duration 15 --fps 16 --motion pan-right --format all --out glacier_pan.apng
glacier-ai video generate "Camera zoom into the mountain" --image "photo.png" --motion zoom-in --format all --out zoom.apng
glacier-ai video demo
glacier-ai video query frames_dir/ "Describe the motion across frames."
```

Key flags: `--image`, `--frames` (`17`), `--duration`, `--fps` (`16`), `--width` (`832`), `--height` (`480`), `--steps` (`25`), `--guidance` (`5.0`), `--motion` (`pan-left`, `pan-right`, `tilt-up`, `tilt-down`, `zoom-in`, `zoom-out`, `static`, `fluid`), `--format` (`apng`, `gif`, `avi`, `all`), `--seed`, `--out`.

## 4. Vision (`glacier-ai vision`)

Experimental synthetic `VisionPipeline` patchification and analysis utility:

```bash
glacier-ai vision demo
glacier-ai vision query scene.png "Describe the scene" --synthetic-demo
```

## 5. Voice & Speech (`glacier-ai voice`)

Provides neural KittenTTS synthesis, procedural Kokoro glottal formant synthesis, and OpenAI-compatible Whisper speech-to-text:

```bash
glacier-ai voice voices
glacier-ai voice tts "All systems nominal." --out speech.wav --voice af_heart --speed 1.0 --play
glacier-ai voice stt speech.wav
glacier-ai voice demo --play
```

Built-in 16 voice IDs:
- **US Female:** `af_heart`, `af_bella`, `af_sarah`, `af_sky`
- **US Male:** `am_adam`, `am_michael`, `am_echo`, `am_eric`
- **UK Female:** `bf_emma`, `bf_isabella`, `bf_alice`, `bf_lily`
- **UK Male:** `bm_george`, `bm_lewis`, `bm_daniel`, `bm_fable`
