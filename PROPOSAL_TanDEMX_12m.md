# TanDEM-X Science Proposal — DRAFT (ready to submit)

**Where to submit:** https://tandemx-science.dlr.de  → register → "Submit a proposal"
(TanDEM-X DEM / edited DEM, scientific use). Free for research; approval ~2–6 weeks.

Fill the personal fields with your details; the scientific text below is ready to paste.

---

## Administrative fields

- **Proposal title:** Super-resolution and void filling of the High Mountain Asia 8 m DEM using TanDEM-X 12 m for Himalayan terrain analysis
- **Principal Investigator:** [Your full name]
- **Institution:** Indian Institute of Technology Jodhpur (IIT Jodhpur), India
- **Email / affiliation:** [your institutional email]
- **Co-investigators / supervisor:** [Professor's name, IIT Jodhpur]
- **Category:** Scientific use — Land / Topography / Cryosphere
- **Requested data:** TanDEM-X DEM, 0.4 arcsec (~12 m) edited DEM (and, if available, the
  associated Height Error Map / WAM auxiliary layers)
- **Area of interest (bounding box, WGS84):** 30.0–33.5° N, 74.5–85.5° E
  (NW Indian Himalaya — Himachal Pradesh, Uttarakhand — plus a Nepal validation tile)
- **Data volume:** ~10–20 1°×1° tiles

---

## Abstract (paste)

The High Mountain Asia (HMA) 8 m DEM is the highest-resolution open elevation dataset
over the Himalaya but contains extensive voids (up to ~65 % of pixels in steep, glaciated
terrain) that limit its use for slope-susceptibility and glacier studies. We have built and
rigorously validated (against ICESat-2 ATL06) a processing and assessment framework for
filling these voids and for super-resolving 30 m global DEMs to 8 m. Our controlled
experiments show that the freely available 30 m Copernicus GLO-30 DEM (itself a TanDEM-X
derivative) does not contain recoverable sub-30 m terrain detail when paired with
Sentinel-2 optical imagery (high-frequency predictive R² ≈ 0.05), so learned
super-resolution cannot exceed bilinear interpolation with those inputs. The limiting factor
is the information content of the input DEM. We therefore request the TanDEM-X 12 m edited
DEM, whose native resolution actually contains the fine-scale terrain structure required, to
(i) serve as a high-resolution input for a learned 12 m→8 m / void-filling model and (ii)
provide an independent high-resolution reference for validating reconstructed terrain. The
outcome will be an improved, void-free 8 m Himalayan DEM and a transferable model for
regions lacking high-resolution coverage.

## Scientific objectives (paste)

1. Fill the voids in the HMA 8 m DEM using TanDEM-X 12 m as the high-resolution auxiliary
   source, replacing the current Copernicus-based fill (validated at ~11–12 m MAE vs
   ICESat-2) with a TanDEM-X-based fill expected to approach the ~2–4 m accuracy of
   TanDEM-X / HMA.
2. Train and evaluate a terrain super-resolution / fusion model that uses TanDEM-X 12 m
   (which contains genuine fine-scale detail, unlike Copernicus 30 m) to generate
   consistent 8 m terrain, transferable to Himalayan areas without HMA coverage.
3. Validate all products independently against ICESat-2 ATL06 with rigorous vertical-datum
   handling (WGS84 ellipsoidal frame) and report bias, MAE, RMSE split by void / non-void
   and by slope class.

## Methodology (paste)

Inputs: TanDEM-X 12 m edited DEM (requested), HMA 8 m DEM, Copernicus GLO-30, Sentinel-2
L2A, ICESat-2 ATL06. All layers are co-registered to a common 8 m grid in the WGS84
ellipsoidal frame (we have established that HMA and ICESat-2 are ellipsoidal while
Copernicus is EGM2008, and handle the geoid accordingly). We will (a) use TanDEM-X to fill
HMA voids via direct datum-aligned substitution and residual fusion, and (b) train a
deep model (dual-stream attention / CNN) to map TanDEM-X 12 m + terrain + optical features
to 8 m, supervised on valid HMA pixels and evaluated on held-out tiles and held-out
ICESat-2 tracks. Accuracy is reported against ICESat-2 as the independent reference.

## Expected outcomes (paste)

- A void-free, datum-consistent 8 m DEM of the NW Indian Himalaya validated against
  ICESat-2.
- A quantitative assessment of how much TanDEM-X 12 m improves void filling and
  super-resolution over Copernicus 30 m (we have the Copernicus baseline already
  established: ~5.96 m overall, ~11–12 m on voids vs ICESat-2).
- A transferable model and an open, reproducible validation framework.
- Intended publication in a remote-sensing / geomorphology journal, with TanDEM-X
  acknowledged per DLR policy.

## Data handling / acknowledgement (paste)

Data will be used solely for the stated scientific research, not redistributed, and the
TanDEM-X DEM and DLR will be acknowledged in all resulting publications in accordance with
the TanDEM-X data-use agreement.
