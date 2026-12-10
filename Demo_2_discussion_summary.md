# Demo 2: discussion summary

Summary of the planning talk (10 Dec) together with the analysis decisions from 9-10 Dec. The slide outline itself is in `Demo_2_contents.md`.

## Format

- Aim for 10-15 minutes of presentation; at 20 minutes we should already be done. Last time every group ran to about half an hour including questions.
- The course points are a guideline, not a fixed order.
- Main difference from Demo 1: this time we explain *how* it is possible to see water with the camera. Our idea is simple; the hard part is the physics, not the computer vision, so that is where the explaining goes.

## Agreed flow

1. **What we're doing:** estimating moisture with a hyperspectral camera. No company or dryer story up front.
2. **How it is possible:** the water dip at 970 nm.
3. **How we approached it:** the material (hand out sample bags), the setup (lamps, dark background, white panel: everything fixed so the only change in reflectance is the water), adding water step by step and imaging each step.
4. **The data:** the dark and light samples, the two image series (sessions), and what we get per line or image: the reflectance in the bands of interest.
5. **Spectrum graphs:** point to the dip; show how the series differ.
6. **Dip analysis:** how we calculate the dip.
7. **Models:** turning dip values into moisture.
8. **Results.**
9. **Live demo:** after the dip analysis and the models at the earliest, since those are needed to understand it. Possibly before the results, or used to explain parts of them.
10. **Work involved, conclusions, future work.**

## Dip analysis: two methods, both presented, both in the results

- **With dry reference** (what we spent the most time on, likely the main result): compare each spectrum with the same sample's dry spectrum, -log10(R / R_dry), then remove the straight line between 930 and 1000 nm. Easy and accurate when the dry spectrum is known. Weakness: you need a dry reading of exactly that material, and when testing on L2 the dry reference is always L2's own.
- **Without dry reference:** the plain dip, but with a 2nd-order fitted baseline instead of the straight line. Simple to add; not built yet.
- Point to make: with a dry reference this is fairly easy; without one it gets hard and accuracy takes a hit. In practice a dry reference is possible (dry a small part of the sample separately before the run) but it is much better if the camera does not need one.
- Leads naturally into future work: estimating the dry reference from the measurements we do have.
- Why the dry reference was needed (from the analysis): the second session sits about 0.05 lower in dip depth than the first, more than the whole dry-to-wet range, because the lamp and white panel moved. The dry reference removes that offset and the dark/light offset. What remains is a different shape of the moisture response between the sessions.

## Models

- Present all four at a high level: the manual single-feature dip line (a good reference), PLS, SVR, and the neural net. Enough that people can follow the results, not enough to teach SVR.
- PLS and SVR are what the papers we found used; the net is ours. Eirikur's net gets the dip spectrum (the dip value at every band), not the raw reflectance.
- For the net: mention TensorFlow and that the hyperparameters were optimised, and which came out on top.
- Open: whether SVR earns its slot. If it lands on par with the net, it could be mentioned briefly as "tried because the papers used it". Leaning towards showing all of them, but keep the focus on the dip analysis.
- Current numbers (dry reference, trained on all four samples, checked on left-out steps): PLS average error 3.0 points, SVR 2.5. Trained on D1, L1 only, checked on D2, L2: PLS 9.1, SVR 11.0 (SVR bends to the first session's shape, which is wrong for the second).

## Results to show

Candidate comparisons, not all decided:

- Train on L2, test on held-out steps of L2: same material, very accurate. Possibly only as a short interlude, or cut, since it is not the realistic case.
- Train on all four, test on held-out steps of all four. What we have now.
- Train on three samples, test on the fourth (e.g. train L1, L2, D2, test D1; train on both second-session series because they are longer). The most realistic: in a dryer the material is always a slightly different, unseen sample. Not built yet.
- B1 as an unseen material: in principle the ideal test, but the series is sketchy (coarse, free water, few steps), so it may not prove much. Our earlier PLS check (9 Dec, older settings) overestimated B1 badly, more and more with moisture: RMSE 16-23 points, true 69 % read as 96-103 %. B1 seems to respond about 1.5 times as strongly to water as the others.
- The banana: way off, showing the model only works on the material it was trained on.
- Glass and the other test areas: a curiosity, maybe skip.
- With vs without dry reference, as above.

How to present the numbers:

- Main number: mean absolute error (MAE), shown as "average error, in percentage points". Easy to explain. Careful not to call it "accuracy %": an error of 3 points is not 97 % accuracy.
- Main plot: estimated vs true moisture, the perfect diagonal and the grey ±10-point band (our target). Seeing the points inside the band says more than a number. Already in `analysis/pls.ipynb`.
- Idea from Eirikur's earlier work: prediction error against moisture, with the 10 % line and percentiles. Open whether the error grows or shrinks with moisture.

## Live demo

- A set of images passes underneath, one line analysed at a time, like a line camera over a conveyor or moving band. Show the current line's estimated moisture, maybe a short running average.
- Order the images from wettest to driest so it looks like the dryer working. Slightly staged, but it shows the intended use and that we built a line-scan pipeline. (In a real dryer each camera would see roughly constant moisture, with several cameras along the way.)
- Implementation: one long image that moves, rather than redrawing a conveyor, to keep it light.
- `main.py` only runs the dip-line model today; to run PLS or SVR live it needs the dry reference of each image's sample passed to `predict`.
- Projector: the screen went black last time. Suspected refresh-rate mismatch or HDR on macOS; check on the projector beforehand.

## Practical

- Hand out the leftover sample bags (promised the rest to someone downstairs after Friday).
- Find better words than "wetting/moistening" before presenting.

## To build or decide before Friday

- [ ] Dip analysis without dry reference (2nd-order baseline), with results
- [ ] Train-on-three, test-on-the-fourth results
- [ ] Decide which result comparisons make the slides
- [ ] Neural net results on the same data and splits (Eirikur), and which cross-validation it uses
- [ ] Decide on SVR's role
- [ ] Error-vs-moisture plot, if we use it
- [ ] Live demo: moving-image view, dry reference passed to the models in `main.py`
- [ ] Projector check
