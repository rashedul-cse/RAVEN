#!/bin/sh
# Luxembourg SUMO Traffic scenario (https://github.com/lcodeca/LuSTScenario), SUMO 1.29 (pip package eclipse-sumo).
# Run inside LuSTScenario/scenario. Simulates 6:45-10:00 with 2 s floating-car output; 7:30-9:50 is used.
sumo -c due.actuated.sumocfg -b 24300 -e 36000 --fcd-output am.fcd.parquet --device.fcd.period 2 \
     --summary-output am.summary.xml --tripinfo-output /dev/null --no-step-log true --verbose false --no-warnings true
# Then: python code/lust_extract.py  (needs pyarrow; writes .cache/lust_out/box.npz)
