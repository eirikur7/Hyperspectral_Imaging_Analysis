# Demo 1 briefing: Seeing moisture

Draft, 2026-12-06

## Purpose and requirements

This doc gives the context needed to build and present demo 1 (presentation 2 of 3): a proposed slide structure, talking points, the reasoning behind each result, and the numbers. The project framing is a **feasibility check**: can a hyperspectral camera tell wet from dry fish meal at all, given two weeks and two samples. Accuracy is not the claim.

**Format:** 10-12 minutes, slides submitted as PDF. Requirements and rubric are in `cv_descriptions/project_10_demo1/description.md`.

| Rubric item | Points | Covered on slide |
| --- | --- | --- |
| Evolution of the project idea | 2 | 3 |
| Status vs min and max goals (measurable) | 2 | 2 |
| Background: papers, systems, software, data sets | 3 | 5 |
| Tested methods clearly described | 3 | 6-10 |
| Performance measures described and justified | 2 | 11 |
| Acceptable performance justified | 2 | 11 |
| Current values based on measurements | 2 | 10-11 |
| Live demo showing strengths and weaknesses | 2 | 12 |
| Division of labour, most challenging, most time-consuming | 3 | 13 |
| Changes to plan, final demo goal with target numbers | 3 | 14 |

Main sources for details: `spectral/other/report.md` (running log of facts, results and decisions), the notebooks in `spectral/analysis/`, and the presentation 1 deck `spectral_material/presentation_1_final.pptx`.

## The project in one page

The water signal at 970 nm is there in fish meal, but only after removing the slope of the spectrum. Within one sample it tracks moisture well. Between the dark and light samples there is an offset, which is the main open problem.

### Problem

Industrial fish meal dryers need the output at the right moisture. Too wet means mould, too dry means scorched protein and wasted energy. Moisture is measured today with probes (one spot, salt damages them) or lab tests (slow, need a sample). The idea is a camera looking into the dryer that sees water continuously.

### Camera

**Specim IQ** hyperspectral camera: 204 bands from about 397 to 1004 nm (about 3 nm apart), 512 x 512 pixels, 12-bit sensor (4095 = saturated). Every pixel has a full spectrum instead of 3 colours. Water absorbs light at **~970 nm** (O-H bond, second overtone) and weakly at ~740 nm. The strong water bands (1450, 1940 nm) are outside this camera's range, so the signal is weak.

### Material

Real material from a company: salmon faeces, called **fish meal** in the project. Two samples collected on different dates: a **dark** one (series **D1**) and a **light** one (series **L1**).

### Data collection (2 Dec, one full day)

- Start with "dry" meal in a dish, add water in steps, mix, seal ~10 min so the water spreads, flatten, weigh, image.
- Setup: camera straight down at 50 cm, two halogen studio lamps left and right at ~45 degrees and 46 cm, room lights off, a white reference panel in every image.
- **D1:** 12 steps, images 099-139, moisture 6 % to 66 %. **L1:** 14 steps, images 140-184, moisture 5 % to 72 %.
- Each step imaged 2-5 times with different exposure times (2-60 ms). 83 usable shots, 26 steps.
- Moisture (ground truth) comes from the weights: water / total mass (wet basis). The starting moisture of the dry meal is **assumed 6 %**, not measured. No oven drying is done.

### Processing (image to spectrum)

1. Draw two regions by hand per image: a box on the white panel and a circle on the fish meal.
2. Subtract the camera's dark reference (sensor signal with the shutter closed).
3. Reflectance = (pixel - dark) / (white panel - dark), per band. This corrects for lamp brightness and exposure time.
4. Store mean, median and percentiles of the circle per band in `spectra.csv`.

The result matches the camera's own reflectance output within ~0.5 %, which confirms the processing.

### Key findings so far

- The plain spectrum does not show a visible 970 nm dip, unlike a banana test image.
- **Removing the slope** (dividing by a straight line from 930 to 1000 nm) reveals the dip. Its depth rises steadily with moisture.
- The simple water index R970/R900 from the presentation 1 plan **does not work** on this material.
- The dip depth predicts moisture with ~5-7 % typical error within one sample, but ~23 % when a fit on one sample is used on the other.
- The water signal is visible per pixel in a dip depth map, and averaged per image line it is stable enough to run line by line like a conveyor.

## Slide structure and talking points

Fourteen slides in about 11 minutes, roughly 45-60 seconds each, with the live demo taking about 2 minutes. Figures come from the notebooks in `spectral/analysis/`. Keep the style plain: descriptive titles, little text, real plots and photos.

### 1. Title

- Seeing moisture: hyperspectral imaging of fish meal, demo 1.

### 2. Goals and status

**Shows:** base and stretch goal, each with a target number and where it stands now.

- **Base goal:** classify fish meal as wet or dry. This was the presentation 1 goal, and it was not known then whether it was possible at all.
- **Stretch goal:** estimate the moisture value itself, roughly.
- **Status:** the water signal is confirmed and a first regression model is in progress. Fill in current numbers from the final model (see slide 11).
- Targets are on slide 14. They need to be measurable, which the rubric checks.

### 3. How the idea evolved

**Shows:** presentation 1 plan next to what is done now.

| Presentation 1 plan | Now |
| --- | --- |
| Water index: compare 970 nm with 900 nm | R970/R900 has no skill on this material. Replaced by the **970 nm dip depth** with the slope removed |
| Learned classifier on all 204 bands | Regression from spectrum to moisture %, then a threshold for wet/dry. PLS tested |
| Test on new samples | Two samples (dark, light). Transfer between them is the main problem |
| Speed: keep up with a line camera | Model runs line by line on image rows, simulating a conveyor |

- Talking point: the goal did not change. Regression gives the stretch goal, and a threshold on it gives the base goal.
- Most of the time went into imaging and understanding the data, not into the model.

### 4. Data collection

**Shows:** a photo of the setup (camera, two lamps, dish, white panel) and an RGB view of a dry and a wet sample. Photos to be added.

- Hydration series: dry meal, add water in steps, mix, seal, weigh, image. Two series, 26 steps, 83 usable shots.
- Moisture from the weights. The dry start is assumed at 6 %. That guess is part of the error margin.
- Imaging both series took a full day.
- The white panel in every image lets each image be calibrated on its own.

### 5. Background: papers, software, data

**Shows:** a small table of papers with material, camera range, moisture range, method and error. Then one line on software and data.

- Common recipe in all the papers: oven-dried reference moisture per sample, mean spectrum of a region, preprocessing (normalising, derivatives), then **PLS regression**. Many then pick a few important wavelengths for a cheap sensor, and apply the model per pixel to get a moisture map.
- **PLS** (partial least squares) in plain words: it squeezes hundreds of correlated bands into a few combined "directions" that best follow moisture, then fits a straight line on those. It is the standard tool when there are many more bands than samples.
- Nobody uses a plain two-band ratio as the final model, which matches our finding.
- Their errors (0.3-4 % moisture) are not comparable to ours: narrow moisture ranges, 70-130 samples, random splits of related samples.
- Software: Python, numpy/pandas, scikit-learn (PLS, logistic regression), matplotlib. Specim's own software was used only to check our reflectance.
- Data: no public fish meal dataset exists, so all data is self-collected. Public sets seen: SpectroFood, DeepHS Fruit.
- Full paper details: see the background table under Numbers.

### 6. The banana test

**Shows:** banana vs fish meal plot (`series_L1.ipynb`, "banana vs fish meal"). Both spectra are divided by their value at 900 nm, so every curve equals 1 at 900 nm by construction.

- An early test image of a banana showed a clear dip near 970 nm. The flesh had a deeper dip than the skin, so the flesh was wetter. The simple ratio worked.
- The fish meal spectra showed **no visible dip**. Since the 970 nm dip is the whole basis of the project, this was a worrying moment.
- Reason: banana is bright and **flat** around 900-1000 nm, so the dip stands out. Fish meal rises steeply, about 40-50 % from 900 to 1000 nm, while the dip is only 3-6 %. The slope hides it.
- Darkness also matters: in a dark material light is absorbed quickly, so it travels a shorter path through the sample, passes less water, and the signal is weaker and noisier.
- Note: a few fish meal curves have a small kink near 905 nm. It comes from saturated shots dropping out of the step average, not from the material.

### 7. Removing the slope

**Shows:** L1 "around 970 nm, slope removed" (one curve per step, coloured by moisture) and "dip depth vs moisture" (`series_L1.ipynb`).

- Each spectrum is divided by a straight line drawn between 930 and 1000 nm. This is called **continuum removal**. The slope disappears and the dip shows as a trough at ~970 nm.
- **Dip depth** = 1 - (value at 970 nm after slope removal). 0 = no dip, 0.05 = 5 % below the line.
- The troughs get deeper in neat order as moisture rises. L1 goes from 0.023 dry to 0.058 wet. D1 rises up to ~50 % and then levels off.
- The dip is not zero when dry: the meal holds some water and the curve is slightly bent.
- The raw reflectance at 970 nm goes down and then up again with moisture, so on its own it can't tell moisture. The dip depth, a shape feature, can.
- The banana dip measured the same way is 0.075, similar to wet fish meal (0.058). So the signal is there, just hidden.

### 8. Seeing water per pixel

**Shows:** from `compare_two_images.ipynb`, L1 image 141 (dry, ~6 %) and 183 (wet, ~72 %): the real images, the water band index map (R900/R970) and the dip depth map, each pair on the same colour scale.

- Water band index map: dry and wet look almost the same. Histograms overlap.
- Dip depth map: clear difference. Dry is blue/purple, wet is yellow-green. Histograms barely overlap.
- Careful: yellow in the map means a deeper dip, not a lighter colour. In the real photo the wet sample is darker.
- Single pixels are noisy (about ±15-25 % moisture). Averaging an image line brings it to about ±4 %, which is why the model works per line.

### 9. Saturation and exposure time

**Shows:** from `single_step.ipynb`: spectra of all shots in one step with saturated parts in red, the slope-removed dips per shot, and dip depth vs exposure time.

- Two large studio lamps were used on purpose to get a strong signal at 970 nm, where the sensor is weak.
- Side effect: the **white panel** saturates (hits 4095) in 700-920 nm on shots over ~8 ms. That affects 66 of 85 images. Shots of 5 ms or less: none saturated. Over 10 ms: all.
- Where the panel saturates, reflectance is wrong (too high), so those bands are marked and not used.
- **970 nm never saturates.** The shots of one step agree within ~0.003 in dip depth, against a change of ~0.03 over the whole moisture range. So exposure time hardly affects the feature that matters.
- More light = more signal at 970 nm. Noise drops up to about 7 ms and then levels off. The 2-3 ms shots are noisier.
- Consequence: models use 923-1004 nm, where every shot is clean. Whole-spectrum models are limited because only 15 of 83 shots are unsaturated everywhere.

### 10. Methods tested

**Shows:** one table of features and their error (see the methods table under Numbers).

- Each feature is fed to a straight-line fit: moisture = a + b × feature.
- Tested: R970/R900 (the presentation 1 index), R970/R930, R970 alone, single bands, best two-band ratios, the 3-band dip depth, and PLS on 923-1004 nm.
- One band: not viable (best ~11-15 % within a sample). Two-band ratios: not much better. Three bands (930, 970, 1000 nm): much better. This means a cheap 3-band sensor could work per sample type.
- PLS on the 970 nm region does a little better than the dip depth within a sample, but has the same problem across samples.
- Selected: dip depth as the main feature, regression to moisture, threshold for wet/dry. PLS is being finalised as the model.

### 11. Performance measures and current numbers

**Shows:** the measures, the test method, and the current numbers.

- **RMSE** (root mean square error) in % moisture points: the typical size of the error. The moisture spread in the data is 21 %, so an RMSE of 21 means no better than guessing the average.
- **Wet/dry accuracy** at a set threshold, plus which way the errors go (wet called dry vs dry called wet). Wet called dry is worse in a dryer, because it leads to mould.
- **Test method:** leave whole steps out. The shots of one step are near-copies, so a random split would leak and look too good.
- Three levels of honesty: within one sample, both samples pooled, and fit on one sample then tested on the other (the real "new material" test).
- **Acceptable level** (justification): this is a feasibility check with two samples, two weeks and no oven-dried reference. A wet/dry call that is right well away from the threshold, and a moisture estimate within about ±10 %, shows the method works. Industrial accuracy (~1 %) would need many samples and lab reference values.
- Current numbers: take them from the final model. Preliminary values are under Numbers.

### 12. Live demo

**Shows:** the model running line by line over an image, like material passing under a line camera on a conveyor.

- Each image row through the sample is averaged, the dip depth is computed, the model gives moisture, and the line is coloured wet or dry. A moisture map builds up row by row.
- Strengths to show: a dry image and a wet image of the same sample are called correctly, and the per-line estimate is steady.
- Weaknesses to show honestly: steps near the threshold are uncertain, and a model fitted on one sample shifts on the other (the dark/light offset).
- Have a recorded fallback in case the live run fails.

### 13. Work involved

- **Division of labour:** with this many unknowns the work was hard to split. It was close teamwork. Analysis was split by case: each person worked through different questions and notebooks.
- **Most time-consuming:** imaging the samples took a full day. Then the analysis took long, because the theory was new and it was often unclear what to look for, so much time went into reading.
- **Particular challenges:** the missing dip (banana test, slides 6-7); white panel saturation (slide 9); the dark/light offset; no measured starting moisture.

### 14. Plan going forward

- **Changes to the plan:** small. The water index from presentation 1 is replaced by the slope-removed dip depth. The classifier becomes regression plus a threshold.
- **Still to decide:** the model type (regression, PLS, SVM, small neural network). And whether the model must work on both samples or one model per sample type. Two samples can't validate a general model.
- **Possible next steps:** add a second feature for the sample difference (brightness or colour), or subtract each sample's own dry dip, which cut cross-sample error from ~23 % to ~7-8 % in a quick test. More samples (D2, L2) if time allows.
- **Final demo targets:** to be set with the final model. A proposal is under Numbers.

## Numbers and terms

All numbers below are from quick checks during the analysis (straight-line fits, whole steps left out), not from the final model. Replace them with the final model's numbers where they overlap.

### Methods table (RMSE, % moisture)

| Feature | Within D1 | Within L1 | Both pooled | Fit D1, test L1 | Fit L1, test D1 | Correlation with moisture (D1 / L1) |
| --- | --- | --- | --- | --- | --- | --- |
| R970/R900 (presentation 1 index) | 23.5 | 25.0 | 21.9 | 21.9 | 20.0 | -0.10 / -0.03 |
| R970/R930 | 21.2 | 22.4 | 21.0 | 22.6 | 24.7 | -0.41 / -0.37 |
| R970 alone | 18.3 | 12.3 | 20.6 | 40.6 | 42.8 | -0.60 / -0.86 |
| Dip depth 930-970-1000 nm | 7.3 | 5.2 | 12.8 | 23.4 | 23.1 | 0.94 / 0.98 |
| Dip depth minus the sample's own dry dip | - | - | - | 7.1 | 8.5 | - |
| PLS on 923-1004 nm, 2-3 components | 3-5 | 3-5 | 6.4-8.3 | 10-25 | 10-25 | - |

An RMSE of ~21 equals guessing the average. Single bands: best ~15 % (D1), 11 % (L1), 19 % (both).

### Wet/dry (preliminary)

- Logistic regression on dip depth, thresholds of 10, 20, 30 and 45 % moisture.
- Both samples pooled, whole steps left out: **76-86 % correct**.
- Fit on one sample, tested on the other: 56-88 %. All errors go one way: the dark-sample model calls light wet shots dry, and the light-sample model calls dark dry shots wet. This is the offset.
- Weak spot in the data: only one step per series is below ~14 % moisture, which is where a real dryer's decision lies (final fish meal is ~8-10 %).

### The dark/light offset

- Both samples have about the same slope (moisture per unit dip depth), but at the same moisture the dark sample's dip is ~0.01 deeper. That is about 25 % moisture.
- Possible causes (not settled): the material itself (darker, more curved spectrum); the 6 % start moisture guess being wrong for one sample (likely too small to explain it alone); other composition differences.

### Proposed final demo targets

Targets are measured on held-out steps, within one sample type. These are a proposal to confirm with the final model.

| Measure | Target | Preliminary value |
| --- | --- | --- |
| Wet/dry accuracy at a 20 % threshold | 90 % or more | 76-86 % pooled |
| Moisture RMSE | 10 % or less | 5-7 % (dip depth), 3-5 % (PLS) |
| Across samples (fit on one, test on the other) | Reported, no target | ~23 % (dip depth), 7-8 % with dry-dip subtraction |

### Background papers

| Paper | Material | Instrument | Moisture range | Method | Result |
| --- | --- | --- | --- | --- | --- |
| Zhang et al. 2000 | Fish meal, 88 lots | NIR point, 1100-2500 nm | Narrow, commercial | MLR on 3-4 bands, PLS | R ~0.93-0.95, error ~0.3 % |
| Masoum et al. 2012 | Fish meal, 120 samples | NIR point, 1000-2500 nm | 8-11 % | PLS | R² 0.81, error 0.32 % |
| Kandpal et al. 2013 | Cooked chicken, 72 | Hyperspectral 400-1000 nm | 66-73 % | PLS + derivatives | R² 0.94, error 0.7 % |
| Kamruzzaman et al. 2016 | Beef, lamb, pork, 132 | Hyperspectral 400-1000 nm | 44-75 % | PLS, LS-SVM, 10-band MLR | Error 1.4-2.2 % |
| Wang et al. 2024 | Shrimp during drying, 104 | Specim FX10, 400-1000 nm | 16-73 % | SNV + derivative + PLS, image fusion | R² 0.94, error 4.4 % |
| Ru et al. 2026 | Pharmaceutical granules | SWIR 900-1656 nm | Production batches | PLS + band selection, simulated filter camera | R² > 0.80 |
| Okawa et al. 2022 | Wet surfaces (physics) | Multispectral 400-950 nm | - | Physical model | Water darkens and reshapes spectra |

Wang 2024 is the closest match: same wavelength range, similar moisture range, a drying process. Kamruzzaman's 10-band model effectively uses 955 minus 980 nm, a local dip across the water band, which agrees with our dip depth approach. Okawa explains why wet material gets darker: water fills the gaps between particles and light scatters more inside.

### Terms

- **Reflectance:** share of light reflected, per wavelength, relative to the white panel (0-1).
- **Band:** one wavelength channel of the camera (204 in total). Image rows are called lines, not bands.
- **Dark reference:** sensor signal with the shutter closed, subtracted from every image.
- **Saturation:** the sensor hit its maximum (4095). The true value is unknown.
- **Continuum removal / slope removal:** dividing the spectrum by a straight line between two shoulder wavelengths (930 and 1000 nm), so only the dip is left.
- **Dip depth:** 1 - value at 970 nm after slope removal.
- **Water band index (WBI):** R900/R970, a common simple water indicator. Fails here because of the slope.
- **Wet basis moisture:** water mass / total mass.
- **RMSE:** root mean square error, the typical prediction error in % moisture points.
- **PLS:** partial least squares regression. Compresses many correlated bands into a few combinations that follow moisture, then fits a line.
- **Leave-one-step-out:** each step is held out in turn and predicted by a model fitted on the rest.

## Likely questions and open items

### Questions to prepare for

- **Why not oven-dry the samples for a true reference?** Out of scope for a two-week feasibility check. The 6 % start moisture is a stated assumption and part of the error margin.
- **Why does the dark sample have a deeper dip at the same moisture?** Not settled. Candidate causes are listed under the dark/light offset.
- **Why not use the whole spectrum?** White panel saturation leaves only 15 of 83 shots clean over 450-1004 nm. The 923-1004 nm region is clean in every shot and holds the water band.
- **Would this work through a dryer window?** Two images (180, 181) were taken through glass for a later check. Not analysed yet.
- **Could a cheaper sensor do it?** One band: no. Three bands around 970 nm: yes, per sample type.
- **How does this compare to the papers?** Their errors are smaller, but they use narrow moisture ranges, many samples and oven-dried references. Wang 2024 (4.4 % on shrimp, same range) is the fairest comparison.
- **Why leave whole steps out instead of a random split?** Shots of one step are near-copies of each other, so a random split would test on almost the training data.

### Open items before the demo

- [ ] Final model and its numbers (slides 2, 10, 11)
- [ ] Confirm or change the target numbers (slide 14)
- [ ] Wet/dry threshold to use (20 % proposed)
- [ ] Setup photos for slide 4
- [ ] Clean version of the banana plot without the 905 nm kink (slide 6)
- [ ] Live demo script, tested on the presentation laptop, plus a recorded fallback (slide 12)
