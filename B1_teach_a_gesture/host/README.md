# B1 host tools (to add)

Put `b1_host.py` (commands `spot`, `clcheck`, live teach) and `spotcheck.py` here.
`b1_host.py` must send frames in 64-byte chunks (see `hardware/Hardware_Deployment_Final_Report_B1_B3.md`, section 2.2).
`clcheck` reads `../deploy/b1_cl_spotcheck.npz` and writes `../results/final_run/b1_device_measurements.csv`.
