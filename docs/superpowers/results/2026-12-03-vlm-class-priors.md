# VLM class priors (gemma4:12b, digest 6114515d63c1, 2026-12-03)

Text-only, K=5 fresh samples per parameter, temperature 0.8, metres. Combined = median of per-sample p05/p50/p95 (spread = min-max of sample medians). Cited ranges are general-knowledge conventions, approximate; 'no source' where none is known. A cross-check, never a point value.

## bed

| parameter | VLM 5 / 50 / 95 | wide 5-95 | p50 spread | cited | flag |
|---|---|---|---|---|---|
| width | 0.7 / 1.4 / 2 | 0.7-2.1 | 1.4-1.6 | 0.8-1.8 (EN 1957 / common sizes 90,140,160,180 cm) | agree |
| length | 1.9 / 2 / 2.2 | 1.8-2.2 | 2-2 | 1.9-2.0 (EN 1957 / common sizes 190-200 cm) | agree |
| mattress_top_height | 0.4 / 0.55 / 0.85 | 0.4-0.85 | 0.55-0.55 | no source | - |
| mattress_thickness | 0.15 / 0.25 / 0.4 | 0.15-0.45 | 0.25-0.25 | 0.15-0.3 (retail convention, no standard) | agree |
| frame_extra_width | 0.05 / 0.15 / 0.3 | 0.05-0.35 | 0.12-0.15 | no source | - |
| headboard_top_height | 0 / 1.1 / 1.8 | 0-1.85 | 1.1-1.15 | no source | - |
| footboard_top_height | 0 / 0.45 / 0.9 | 0-0.95 | 0.45-0.45 | no source | - |
| bedding_thickness | 0.15 / 0.25 / 0.45 | 0.15-0.55 | 0.25-0.3 | no source | - |
| wall_standoff | 0 / 0.02 / 0.05 | 0-0.05 | 0.01-0.02 | no source | - |

## nightstand

| parameter | VLM 5 / 50 / 95 | wide 5-95 | p50 spread | cited | flag |
|---|---|---|---|---|---|
| width | 0.35 / 0.55 / 0.85 | 0.35-0.85 | 0.5-0.55 | 0.4-0.6 (brief convention 40-60 cm) | agree |
| depth | 0.35 / 0.45 / 0.65 | 0.35-0.65 | 0.45-0.45 | no source | - |
| height | 0.4 / 0.55 / 0.75 | 0.4-0.75 | 0.55-0.55 | 0.45-0.65 (convention: level with mattress top) | agree |
| wall_standoff | 0 / 0.02 / 0.05 | 0-0.05 | 0.01-0.02 | no source | - |

## toilet

| parameter | VLM 5 / 50 / 95 | wide 5-95 | p50 spread | cited | flag |
|---|---|---|---|---|---|
| bowl_width | 0.6 / 0.68 / 0.8 | 0.5-0.85 | 0.65-0.68 | no source | - |
| total_depth | 0.65 / 0.72 / 0.85 | 0.62-0.85 | 0.72-0.75 | no source | - |
| rim_height | 0.38 / 0.4 / 0.43 | 0.38-0.44 | 0.4-0.4 | 0.38-0.46 (EN 997 / EN 33 WC pans, approx. from memory) | agree |
| total_height | 0.75 / 0.82 / 0.95 | 0.75-0.95 | 0.82-0.85 | no source | - |
| wall_standoff | 0.01 / 0.02 / 0.05 | 0-0.05 | 0.02-0.02 | no source | - |

## chair

| parameter | VLM 5 / 50 / 95 | wide 5-95 | p50 spread | cited | flag |
|---|---|---|---|---|---|
| seat_width | 0.4 / 0.48 / 0.65 | 0.4-0.65 | 0.45-0.48 | no source | - |
| seat_depth | 0.4 / 0.45 / 0.55 | 0.4-0.55 | 0.45-0.45 | 0.38-0.48 (dining convention, no standard cited) | agree |
| seat_height | 0.38 / 0.45 / 0.53 | 0.38-0.55 | 0.45-0.45 | 0.43-0.47 (dining convention; EN 1335 office 0.40-0.52) | agree |
| back_height | 0.35 / 0.48 / 0.75 | 0.35-0.85 | 0.45-0.48 | no source | - |
| seat_thickness | 0.03 / 0.05 / 0.12 | 0.02-0.15 | 0.05-0.05 | no source | - |
| leg_width | 0.015 / 0.045 / 0.085 | 0.015-0.09 | 0.04-0.045 | no source | - |
| wall_gap | 0.01 / 0.03 / 0.06 | 0-0.1 | 0.02-0.03 | no source | - |

## refrigerator

| parameter | VLM 5 / 50 / 95 | wide 5-95 | p50 spread | cited | flag |
|---|---|---|---|---|---|
| width | 0.55 / 0.6 / 0.75 | 0.5-0.85 | 0.6-0.7 | 0.55-0.6 (kitchen modular grid 0.60 m / 0.56 niche) | agree |
| depth | 0.55 / 0.65 / 0.85 | 0.55-0.85 | 0.65-0.65 | 0.6-0.65 (kitchen modular grid depth 0.60 m) | agree |
| height | 1.45 / 1.75 / 2.1 | 1.45-2.1 | 1.75-1.75 | 0.85-2.0 (undercounter 0.85 to tall 1.85-2.00 (EN 62552 is performance only)) | agree |
| wall_standoff | 0.02 / 0.05 / 0.1 | 0.02-0.1 | 0.05-0.05 | no source | - |

## hood

| parameter | VLM 5 / 50 / 95 | wide 5-95 | p50 spread | cited | flag |
|---|---|---|---|---|---|
| width | 0.6 / 0.9 / 1.2 | 0.6-1.2 | 0.9-0.9 | 0.6-0.9 (hob-matched 60/90 cm convention) | agree |
| depth | 0.55 / 0.65 / 0.85 | 0.5-0.85 | 0.65-0.65 | no source | - |
| body_height | 0.6 / 0.75 / 0.95 | 0.6-0.95 | 0.75-0.75 | no source | - |
| lower_edge_height | 1.4 / 1.85 / 2.15 | 1.4-2.25 | 1.8-1.9 | 1.55-1.65 (hob 0.90 m + >=0.65 m clearance (EN 60335-2-31 / maker convention)) | VLM median outside cited range |
| wall_standoff | 0.02 / 0.04 / 0.08 | 0.01-0.15 | 0.02-0.05 | no source | samples disagree |

## table

| parameter | VLM 5 / 50 / 95 | wide 5-95 | p50 spread | cited | flag |
|---|---|---|---|---|---|
| width | 0.8 / 1.6 / 3 | 0.8-3 | 1.6-1.8 | no source | - |
| depth | 0.6 / 0.9 / 1.2 | 0.6-1.5 | 0.85-0.9 | 0.8-0.9 (dining table convention) | agree |
| height | 0.72 / 0.76 / 0.85 | 0.7-0.85 | 0.76-0.76 | 0.72-0.76 (dining table convention) | agree |
| top_thickness | 0.02 / 0.035 / 0.08 | 0.02-0.08 | 0.035-0.035 | no source | - |
| leg_width | 0.03 / 0.06 / 0.15 | 0.03-0.15 | 0.06-0.07 | no source | - |
