# WeightLab

> <sub>*Editorial note — coffee before the work*</sub>
>
> ### What the heck is this, and why would anyone do it?
>
> I made this organization as an umbrella for the work I do on LLMs. More precisely, it holds the work I do on
> compressing models, losslessly or with as little loss as I can manage.
>
> Why? There are two answers.
>
> First, I don't have a fancy PC to run big models. I started thinking about how I could run them anyway, and whether
> there were better or just different ways to do it. That led me to the paper that kick-started all of this:
> [bf16-exponent-compression](https://github.com/WeightLab/bf16-exponent-compression). Only when I started looking for
> prior work did I find out that DFloat11 already existed and did much the same, so from then on I built on it.
>
> Second, and above all, because it's freaking fun. I have to admit it's not for everyone, and a bit of an acquired
> taste. But for me, it is.
>
> And let me be clear up front: all of this is made working with Anthropic's Claude (Claude Code). Without using it
> extensively I couldn't do almost anything like this. So bear in mind that I direct, think, decide and approve
> everything that gets published. Almost all the programming, testing and documentation is done by Mr. Claude.

## What's here

WeightLab is about model weights in less memory. The work covers:

- lossless compression of BF16 weights (the DFloat11 format and our own index for it);
- the GPU kernels that read the compressed weights;
- GGUF files for llama.cpp with lower error at the same size.

Each number in these repositories points to a committed file and names its GPU and model; the few that rest on
weaker evidence (a transcribed log, an unsaved run) say so. Failed attempts stay in the record, with the reason they
failed.

## To use

| repository | what it does |
|---|---|
| [df11pack](https://github.com/WeightLab/df11pack) | A [DFloat11](https://github.com/LeanModels/DFloat11) compressor that writes the same files as the official one, byte for byte. Qwen3-8B on one 8-vCPU machine: 40 s and 6.6 GiB of RAM, against 37 min and 27.3 GiB. Needs no GPU. Binaries for Linux, Windows and macOS (Apple Silicon); `pip install df11pack` for the Python function. |
| [dfloat11-weightlab](https://github.com/WeightLab/dfloat11-weightlab) | LeanModels' `dfloat11` package (Apache-2.0), carried on with the same format and API. It loads on transformers 5, MoE checkpoints included. It fixes an out-of-bounds read (`gaps`) and decodes on PyTorch's current stream, so CUDA graphs capture the decode. Its default decoder is faster than the official kernel on some GPUs (1.57x on an RTX 3090, 1.90x on a GTX 1050 Ti) and slightly slower on others (0.96x on an L40S). It also reads idx8 files. Not on PyPI. |
| [mixed-precision-quantization](https://github.com/WeightLab/mixed-precision-quantization) | GGUF files that run unchanged in llama.cpp, with a lower KL divergence from the BF16 model than llama.cpp's own files of the same size. Two methods: one quantization type chosen per tensor, and the k-quant codes tuned block by block. On Qwen2.5-Coder-14B: 0.59-0.65 of the KLD of our Q4_K_M, in a file 0.35% larger (MI300X); our tuned Q4_K_M has 0.77-0.85 of the KLD of bartowski's (A40). Research code; the tuned files are not published. |

## Research

| repository | what it found |
|---|---|
| [idx8-kernels](https://github.com/WeightLab/idx8-kernels) | **idx8** is an 8-bit block index for DFloat11's Huffman code; the files are 0.66% smaller than DF11 on Qwen3-8B. Decode, DF11 kernel time / idx8 time: 1.98x on an A100 and 2.04x (by output rate) on an H200 (Qwen3-8B), 1.45-1.47x on a GTX 1050 Ti (Qwen3-0.6B), 0.98x on an L40S (three 8-14B models). A fused decode + matrix-vector runtime, per token at batch 1 with CUDA graphs, took 0.88x BF16's time on an L40S (Llama-8B) and 0.94x on an RTX 6000 Ada (Qwen3-8B), and 1.12x on an A40, 1.92x on an A100 (Qwen3-8B) and 1.69-2.06x on an H200. Kernels for CUDA, Intel (OpenCL) and AMD (HIP). |
| [df11-kernels](https://github.com/WeightLab/df11-kernels) | Decoders for standard DFloat11 files, read unchanged and decoded bit for bit on every model and GPU tested. Kernel alone, official time / ours: 1.57x on an RTX 3090 (Qwen3-8B), 1.90x on a GTX 1050 Ti (Qwen3-0.6B), 0.96-0.97x on an L40S (three 8-14B models). Also: ports to Intel and AMD, and the evidence behind dfloat11-weightlab's fixes. |
| [gguf-compression](https://github.com/WeightLab/gguf-compression) | Three parts around llama.cpp; the first two are lossless. **A container:** Llama-3.2-1B's Q8_0, Q6_K, Q4_K_M and IQ4_XS files at 93.29-97.19% of their size (zstd -3: 95.63-99.40%), with random access. **BF16 weights kept coded in VRAM** at 0.702-0.704 of their size, with the same tokens as BF16 on the models tested; the code is a fixed 3-bit exponent code from earlier work (NWC, ZipServ). **A change to llama.cpp's matrix-vector kernel** on Pascal GPUs (one warp per block): 0.69-0.89x the time per token on 8 quantized files of 3 models, on a GTX 1050 Ti; it changes the rounding order, so tokens can differ (KLD 0.0006-0.0018). |
| [bf16-exponent-compression](https://github.com/WeightLab/bf16-exponent-compression) | The first project. Its hypothesis was a code needing a 10-byte table instead of Huffman's lookup tables, and it was refuted: the ladder code compresses 0.86 points worse and is 4-58% slower, a tie at best (A100). The idx8 index came out of this work. |

**One finding runs across the repositories.** Whether coded weights run faster than plain BF16 depends on the GPU.
Time per token, coded / BF16, batch 1:

- idx8's fused runtime (idx8-kernels): 0.88x on an L40S (Llama-8B), 0.94x on an RTX 6000 Ada, 1.12x on an A40 and
  1.92x on an A100 (Qwen3-8B), 1.69-2.06x on an H200 (Qwen3-8B, Llama-8B);
- the 3-bit code inside llama.cpp (gguf-compression): 0.58-1.075x on a GTX 1050 Ti (three models), 1.05x on an RTX
  4090 (Qwen2.5-1.5B), 1.84-2.02x on an H100 SXM (granite, Qwen2.5-1.5B).

It paid off on some GPUs and cost up to about 2x on others. For the llama.cpp code, the faster the GPU's memory, the larger
the cost (gguf-compression, sections 64-73); for idx8's runtime there is no such simple order (the A40 lost while the
L40S won). Why is not established.

## How the work is done

- **The norms.** Every repository follows the same norms (`NORMS.md` in each):
  - every number traces to a data file;
  - claims are scoped to what was measured;
  - predictions are committed before each run;
  - tests are shown able to fail;
  - an independent review is run before anything is published.
- **Reporting a problem.** `REPORTING.md` in each repository says how to report a problem or a number that does not
  match.
- **Who made it.** The work is made with Claude Code under one author's direction. Every WeightLab commit carries a
  `Co-Authored-By` trailer (dfloat11-weightlab keeps LeanModels' earlier history as it was).
- **Licence.** Code is MIT, except dfloat11-weightlab (Apache-2.0, as LeanModels/DFloat11) and files derived from
  other projects, which keep their licence; bf16-exponent-compression's documentation and data are CC BY 4.0. Outside
  work used is listed in each repository's `ATTRIBUTION.md`, `NOTICE` or README.
