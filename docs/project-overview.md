# Project Overview: Can Overlapping Cameras Grade Each Other?

This document explains the project from start to finish in plain language. You do not need a computer vision
background to follow it. Technical terms are explained the first time they appear, and the
[glossary](#glossary) at the end collects them.

## Contents

1. [The Problem](#1-the-problem)
2. [The Idea](#2-the-idea)
3. [The Data](#3-the-data)
4. [How the Method Works](#4-how-the-method-works)
5. [How We Tested It](#5-how-we-tested-it)
6. [What We Found](#6-what-we-found)
7. [Limits](#7-limits)
8. [How the Project Was Run](#8-how-the-project-was-run)
9. [Glossary](#glossary)

## 1. The Problem

Many CCTV systems run a *person detector*: software that draws a box around every person in each video frame.
These detectors make mistakes. They miss people, and they draw boxes around things that are not people.

Once a system is installed, nobody checks those mistakes. Checking would need someone to watch the video and
mark every person by hand, and no one does that for live footage. So when a camera's detector gets worse
(the lens gets dirty, the light fades, the video is compressed too hard), nobody notices.

Two numbers describe how well a detector does on a frame:

- **Recall**: of all the people really in view, what share did the detector find? Missing people lowers recall.
- **Precision**: of all the boxes the detector drew, what share are real people? False alarms lower precision.

The goal is to estimate these two numbers for each camera, frame by frame, without anyone marking the video by hand.

## 2. The Idea

In many buildings and public spaces, several cameras look at the same area from different angles. If one
camera says "a person is standing here" and four other cameras also see a person at that exact spot, the first
camera is probably right. If four cameras see a person at a spot and the fifth camera does not, the fifth
camera probably missed them.

So overlapping cameras can act as each other's checkers. This project turns that idea into numbers and tests
whether those numbers match reality.

The method needs one thing: the cameras must be *calibrated*. That means we know exactly where each camera is
and which way it points, so we can work out where any point in its image is on the real floor.

## 3. The Data

The project uses **WILDTRACK**, a public dataset from EPFL in Switzerland.

- Seven cameras film the same outdoor square from different positions, and their views overlap heavily.
- All seven are calibrated and recorded at the same moments.
- 400 moments (about 3 minutes, sampled twice a second) were marked by hand. For every person, the dataset
  gives their position on the ground and a box around them in each camera that can see them.
- The square is busy: 13 to 40 people per frame, 23 on a typical frame.

That gives 7 × 400 = 2,800 *camera-frames* (one camera at one moment). For each one we know the true answer,
which lets us check the label-free estimates.

The method itself never looks at the hand-made labels. They are used only to grade it afterwards.

## 4. How the Method Works

### Step 1: Detect People

A ready-made detector called **YOLO26-s** runs on every frame from every camera. It was trained on a large
general image collection (COCO), not on this dataset, which is how it would be used in a real installation.
We keep the boxes it is at least 50 % sure about.

### Step 2: Put Every Detection on the Floor Map

Each box's bottom-centre is roughly where the person's feet are. Using the camera's calibration, we convert
that image point to a position on the ground, in centimetres. The conversion is a *homography*: a formula
that maps points on a flat floor between the camera image and a top-down map.

Now every camera's detections sit on one shared top-down map of the square.

Before anything else ran, we checked this step. We took the hand-drawn boxes, converted their foot points to
the floor, and compared them with the hand-marked positions. The median gap was 9 cm, which is accurate enough
for the rest of the method.

### Step 3: Only Judge a Camera on What It Can See

Each camera covers part of the square. Before blaming a camera for missing someone, we check that the spot
is inside that camera's view. A camera is never marked down for a person it could not have seen.

### Step 4: Let the Other Cameras Vote

To grade one camera, say camera 3, we ignore its own detections and look at the other six.

- Detections from different cameras that land within 50 cm of each other on the map are grouped together.
- A group seen by at least 2 of the other cameras counts as a *pseudo-person*: a person we are fairly sure
  is there, even though nobody labelled them.

Leaving camera 3 out matters, because otherwise camera 3 would be voting on itself.

### Step 5: Estimate Recall and Precision

- **Estimated recall** of camera 3 = the share of pseudo-people in camera 3's view that camera 3 also detected
  (within 50 cm).
- **Estimated precision** of camera 3 = the share of camera 3's detections that at least one other camera
  confirms (within 50 cm). Detections in spots no other camera can see are skipped, since nobody can check them.
- **Health score** = a single number combining the two (their harmonic mean, like an F1 score). A falling
  health score is the warning sign.

## 5. How We Tested It

### The True Answer

For every camera-frame we also computed the real recall and precision by comparing the detector's boxes with
the hand-drawn boxes. The two match when they overlap enough (an *IoU* of at least 0.3; IoU is the overlap
area divided by the combined area).

### What We Compared Against

An estimate is only interesting if it beats simpler options. We used two simple methods that look at one
camera alone:

1. **Mean confidence.** The detector reports how sure it is about each box. Average those numbers: low
   confidence might mean the camera is struggling.
2. **TTA consensus** (test-time augmentation). Run the detector again on slightly changed copies of the same
   image (mirrored, shrunk, brightened) and see whether it finds the same boxes. A detector that changes its
   answer a lot is probably unsure. This follows a published method called the Cumulative Consensus Score.

### Breaking Cameras on Purpose

To see whether the health score can spot a failing camera, we damaged one camera's video at a time, in four
ways and at three strengths each:

| Damage | Mild | Medium | Severe |
|---|---|---|---|
| Blur (out of focus) | slight | clear | heavy |
| Low light (dark, grainy) | 40 % brightness | 20 % | 10 % |
| JPEG compression (blocky video) | quality 20 | 10 | 5 |
| Noise (static) | light | medium | heavy |

### The Four Questions

1. **Estimation**: does the agreement score follow each camera's true recall and precision better than the
   two simple methods?
2. **Fault detection**: when one camera is damaged, does its health score drop enough to single it out?
3. **What it needs**: how many overlapping cameras does the method need?
4. **Crowd effect**: is the score just measuring how crowded the scene is?

### Rules Fixed in Advance

All questions, measures and settings were written down before any result was computed, including what would
count as success. This is called *pre-registration*. It stops anyone from adjusting the method until the
numbers look good. Three settings were changed after inspecting the data but before any results:

- The overlap needed to count a correct box was lowered from 0.5 to 0.3. The dataset's hand-drawn boxes are
  narrower than the detector's boxes, so at 0.5 many correct detections counted as mistakes. Results at 0.5
  are still reported and give the same ranking.
- The detector became YOLO26-s instead of the larger YOLO26-m plus two others, because everything runs on an
  ordinary computer without a graphics card. The original plan would have taken about 11 hours.
- The damage test uses 50 frames per case instead of 100, also to save time.

## 6. What We Found

The main measure is **Spearman's ρ** (rho). It answers: when the true value goes up, does the estimate go up
too? 1 means they always move together, 0 means no relationship. Every number comes with a 95 % confidence
interval, the range the true value very likely falls in.

### Question 1: Estimation (The Method Wins)

| How well each method follows the truth (ρ) | Agreement (ours) | Mean confidence | TTA consensus |
|---|---|---|---|
| Recall | **0.56** | 0.47 | 0.24 |
| Precision | **0.40** | 0.13 | 0.19 |

Our method follows both true recall and true precision more closely than either simple method, and the
confidence intervals do not overlap. This meets the success rule set in advance.

The gap is largest for precision. Mean confidence barely tells you anything about false alarms (0.13), while
cross-camera agreement does (0.40).

### Question 2: Fault Detection (No Better Than the Simple Methods)

We measured how well each score picks out the damaged camera from the six healthy ones, using *AUROC*. An
AUROC of 0.5 is a coin flip, 1.0 is perfect, and we counted 0.9 or more as "flagged".

| Damage (severe) | Agreement (ours) | Mean confidence | TTA consensus |
|---|---|---|---|
| Blur | 0.77 | 0.66 | 0.62 |
| Low light | 0.94 | 0.94 | 1.00 |
| JPEG | 0.94 | 0.94 | 0.82 |
| Noise | 0.75 | 0.71 | 0.88 |

- Our score flags low light and JPEG only at the severe level, where the camera's real recall has fallen from
  0.68 to 0.15–0.18. Mean confidence does the same.
- No method reaches the flag line for blur or noise. Ours does best on blur.
- TTA consensus flags low light even at the mild level, where the camera's real recall has not dropped at all
  (0.67 against 0.68). It notices that the image looks different, not that the detector got worse.

### Question 3: What It Needs (More Cameras Help)

We repeated the estimate using every possible group of 2 to 7 cameras.

| Cameras used | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|
| Precision ρ | 0.15 | 0.21 | 0.29 | 0.33 | 0.37 | 0.40 |

The precision estimate improves with every camera added. With only two or three cameras, the result depends
heavily on which cameras you pick, because some pairs barely overlap. (Recall follows a similar trend from
3 cameras up. With 2 cameras the recall estimate has to work from a single other camera, so it is not
directly comparable.)

We also tried other settings for exploration only. A matching distance of 75 to 100 cm instead of 50 cm would
have scored higher. We did not switch to it, because choosing settings after seeing results is the kind of
tuning the advance rules forbid.

### Question 4: Crowd Effect (It Explains the Recall Advantage)

In crowds, people hide behind each other, so every detector misses more people, and the true recall drops.
Our recall estimate drops in crowds too. To separate the two, we measured how well each method follows the
truth when the number of people in view is held fixed:

| With crowd size held fixed (ρ) | Agreement (ours) | Mean confidence | TTA consensus |
|---|---|---|---|
| Recall | 0.33 | 0.33 | 0.15 |
| Precision | **0.47** | 0.43 | 0.35 |

- For recall, most of our advantage came from the crowd effect. With crowd size held fixed, ours and mean
  confidence are tied.
- For precision, our estimate does not depend on crowd size and keeps a small lead.

### The Result in One Paragraph

Cameras that overlap can grade each other better than each camera can grade itself, and the method met its
pre-set success rule. Most of the recall advantage comes from the method noticing crowds, though, and the
precision advantage shrinks once crowd size is taken into account. As an alarm for a failing camera, it only
reacts once the camera is badly broken, the same as the simplest method.

## 7. Limits

- One detector, one scene and about 3 minutes of footage. Other places, other detectors or night-time video
  could behave differently.
- The camera damage is simulated, not recorded from real faulty cameras.
- The method checks whether a spot is inside a camera's view, but not whether someone is blocking it. A camera
  can be blamed for missing a person hidden behind someone else.
- The method needs calibrated cameras that overlap. It does not apply to cameras watching separate areas.

## 8. How the Project Was Run

Everything runs with one command, `python -m mcdm all`, on an ordinary computer without a graphics card. The
command:

1. downloads WILDTRACK (6.8 GB) from EPFL,
2. runs the floor-map check and stops if it fails,
3. runs the detector on all frames, including the damaged copies, and saves the results,
4. computes all four questions,
5. draws the figures.

The full run took about 4 hours. The results are in the `results/` folder, the settings in
`configs/default.yaml`, and the code in `src/mcdm/`. The README lists the setup steps.

## Glossary

| Term | Meaning |
|---|---|
| AUROC | How well a score separates two groups (here, the damaged camera from the healthy ones). 0.5 is a coin flip, 1.0 is perfect. |
| Calibration | Knowing each camera's position, direction and lens, so image points can be converted to real-world positions. |
| Camera-frame | One camera at one moment. |
| Confidence interval (95 %) | The range the true value very likely falls in. Narrow means precise. |
| Detector | Software that draws a box around each person in an image. |
| Ground truth | The correct answer, marked by hand. Used only to grade the method. |
| Health score | One number per camera-frame that combines estimated recall and precision. |
| Homography | A formula that converts points on a flat floor between a camera image and a top-down map. |
| IoU | Overlap between two boxes: the shared area divided by the combined area. |
| Pre-registration | Writing down the questions, measures and success rule before seeing any results. |
| Precision | Of the boxes the detector drew, the share that are real people. |
| Pseudo-person | A spot where at least two other cameras agree a person is standing. |
| Recall | Of the people really in view, the share the detector found. |
| Spearman's ρ | How closely two numbers rise and fall together, from -1 to 1. |
| TTA (test-time augmentation) | Running the detector on altered copies of an image to see whether its answer stays the same. |
| WILDTRACK | The public seven-camera dataset used in this project. |
| YOLO26-s | The ready-made person detector used here. |
