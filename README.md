<h1 align="center">MeterFold: Compact Camera Controllers<br>for 3D Gaussian Splatting</h1>

<p align="center">
  <a href="#abstract">Abstract</a> &nbsp;·&nbsp;
  <a href="#how-it-works">Method</a> &nbsp;·&nbsp;
  <a href="#results">Results</a> &nbsp;·&nbsp;
  <a href="#getting-started">Quick start</a> &nbsp;·&nbsp;
  <a href="meterfold/">Source</a>
</p>

<p align="center"><strong>1.433 MB → 19.12 kB</strong> per camera file &nbsp;·&nbsp; <strong>28.2% smaller</strong> scene packages &nbsp;·&nbsp; 15 scenes</p>

<p align="center">
  <a href="assets/pipeline.png"><img src="assets/pipeline.png" width="100%" alt="The camera compiler learns from training renders. At inference, the folded controller adjusts a new view."></a>
  <br>
  <em>Compile the camera once. Keep the Gaussian scene unchanged. The two-sensor example is Struktur28.</em>
</p>

## Abstract

As 3D Gaussian scenes become more compact, the camera controller that adjusts exposure and color for each view accounts for a growing share of the download. We present MeterFold, a post-training method that compresses the controller while preserving its response to changes in viewpoint. MeterFold renders calibration views from the reconstructed scene and measures how perturbations of each camera control affect the displayed colors. These sensitivities guide the choice of low-rank directions in each layer. A signed decomposition folds the affine responses between adjacent low-rank layers into a shared map. We refit this map after quantization to compensate for errors from preceding layers.

At the same mean rank, folding reduced camera storage by 19.7% with a change of less than 0.0002 in RGB root mean square error on a 0–255 scale. Across 15 compact scenes from three public datasets, MeterFold reduced the mean camera file size from 1.433 MB to 19.12 kB and the mean size of the complete scene package by 28.2%. On 302 held-out views, an average of 99.99% of pixels per scene matched the original camera output to within one level in every 8-bit color channel.

## How it works

1. **Measure the display response.** Perturb the exposure and eight color controls on rendered training views. The resulting 9 × 9 metric gives more weight to directions that visibly change the image.
2. **Allocate rank.** Use the measured sensitivity to select low-rank directions and divide a fixed budget among the three hidden layers of each sensor's controller.
3. **Fold and refit.** Combine the affine parts of adjacent layers and retain the nonlinear residuals. Refit the shared map using the quantized upstream features.

<p align="center">
  <a href="assets/folding.png"><img src="assets/folding.png" width="92%" alt="Signed folding splits a ReLU response into an affine shortcut and a residual branch."></a>
  <br>
  <em>Signed folding between two bottlenecks. Only the residual branch needs the switching units.</em>
</p>

## Results

The reference is the original camera's output on the **same rendered views**. Package size includes the scene and camera. RGB errors use the 0–255 scale; agreement requires all three channels to be within one level. Each scene has equal weight.

| Camera | File (kB) ↓ | Package (MB) ↓ | RGB RMSE ↓ | Agreement ↑ |
|:--|--:|--:|--:|--:|
| Original PPISP | 1,433.07 | 5.014 | 0 | 100% |
| MeterFold · rank 6 | 12.68 | 3.594 | 0.24235 | 98.5040% |
| **MeterFold · rank 12** | **19.12** | **3.600** | **0.09998** | **99.9904%** |
| MeterFold · rank 20 | 28.22 | 3.609 | 0.04456 | 100% |

<table>
  <tr>
    <td width="50%" align="center" valign="middle"><a href="assets/path.png"><img src="assets/path.png" alt="Struktur28: equal-weight and MeterFold errors on a common log scale along a 12-view path."></a></td>
    <td width="50%" align="center" valign="middle"><a href="assets/storage.png"><img src="assets/storage.png" alt="Full scene package savings by scene, from 14.4% to 54.3%."></a></td>
  </tr>
  <tr>
    <td align="center">Struktur28 · display error along a camera path</td>
    <td align="center">All 15 scenes · storage savings at rank 12</td>
  </tr>
</table>

## Getting started

Use Python 3.10+, [CUDA-enabled PyTorch](https://pytorch.org/get-started/locally/) and the [PPISP CUDA extension](https://github.com/nv-tlabs/ppisp). Install MeterFold in the environment that runs your fitted PPISP model.

```bash
git clone https://github.com/SKLEC1/MeterFold.git
cd MeterFold
python -m pip install -e .
```

### Compile and render

Pass the fitted `isp` with its default controller architecture, a list of unique training frame names, and a map from each name to a zero-based sensor index. Include every sensor. Your `render_linear(name)` callback should return an **H × W × 3 float32 CUDA tensor** before camera processing.

```python
from meterfold import Meter, compile_camera

path, metadata = compile_camera(
    isp.eval(), train_names, sensor_index, render_linear, "outputs/scene", rank=12
)

# At a new view, the compact file replaces the fitted camera network.
camera = Meter(path)
linear_rgb = render_linear(query_name)
display_rgb = camera(linear_rgb, sensor=0).clamp(0, 1)
```

Choose mean rank **6**, **12** (default) or **20**. The [compiler](meterfold/compiler.py) writes `stable.mfc` to a new or empty destination and never overwrites an existing camera file. For multiple sensors, pass the matching sensor index at render time.

To inspect the nine predicted controls without the CUDA extension, load a compiled file with the [CPU reader](meterfold/meter.py):

```python
controls = Meter(path, device="cpu").controls(linear_rgb.cpu(), sensor=0)
```

## Acknowledgments

We thank the teams behind [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting), [PPISP](https://github.com/nv-tlabs/ppisp) and [SPZ](https://github.com/nianticlabs/spz).

Benchmarks: [ETH3D](https://www.eth3d.net/) · [Mip-NeRF 360](https://jonbarron.info/mipnerf360/) · [NVIDIA PPISP](https://huggingface.co/datasets/nvidia/PhysicalAI-NuRec-PPISP). The diagrams and renderings use the Struktur28 scene from NVIDIA's PPISP dataset ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
