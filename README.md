# MeroryKernelDiscovery

This repository contains the Julia code used in the paper *Analytic memory kernel discovery for integro-differential equations using neural
networks*, where we demonstrate how small neural-network corrections can improve the quantitative accuracy of mode-coupling theory (MCT). The project consists of two main parts:

1. **SchematicMCT.jl**  
   A simplified "schematic" model of MCT, where a single correlator is evolved with a memory kernel. This file reproduces the illustrative results in the first part of the paper.

2. **MCTKernelCorrection.jl**  
   A realistic application to a single-component Weeks–Chandler–Andersen (WCA) liquid, using Brownian dynamics simulation data from  
   > Pihlajamaa, P. *et al.* *Unveiling memory effects in glassy dynamics*. SciPost Phys. **15**, 217 (2023).  

   Here, the neural network learns a correction to the microscopic MCT memory kernel at fixed wave number k = 7.0. This script produces the figure shown in the second part of the paper.

The output figures are written to the Figs/ directory.

---

## Requirements

- Julia 1.11  
- All dependencies are listed in Project.toml / Manifest.toml.

To install the required packages, simply run:

```julia
import Pkg
Pkg.activate(".")
Pkg.instantiate()
```
This will create the correct package environment for the project in the current folder.

---

## Reproducing the Results

### Step 1: Schematic MCT model
To run the schematic example and generate its figures:

julia --project SchematicMCT.jl

Figures will be saved to Figs/.

### Step 2: WCA liquid kernel correction
To run the realistic WCA example:

julia --project MCTKernelCorrection.jl

Figures will again be written to Figs/.

---

## Directory Structure

.
├── SchematicMCT.jl          # Schematic MCT example
├── MCTKernelCorrection.jl   # Neural correction for WCA liquid
├── Project.toml             # Julia project dependencies
├── Manifest.toml            # Exact package versions
└── Figs/                    # Output figures

---

## Citation

If you use this code, please cite the associated paper:

> ??????

---

