"""Extract a dense 3 km x 3 km box (plus margin) from the LuST floating-car output into a compact npz.
Run in an environment with pyarrow."""
import os, sys, numpy as np, pyarrow.parquet as pq, pyarrow.compute as pc, pyarrow as pa

WD = os.environ['CS_WORKDIR']
src = os.environ.get('LUST_SRC', WD + '/.cache/lust_out/am.fcd.parquet'); dst = os.environ.get('LUST_DST', WD + '/.cache/lust_out/box.npz')
T0, T1 = 26940., 35400.          # 7:29 to 9:50
BOX, MARGIN, CELL = 3000., 1500., 250.
cols = ['timestep_time', 'vehicle_id', 'vehicle_x', 'vehicle_y', 'vehicle_speed', 'vehicle_lane', 'vehicle_pos']
pf = pq.ParquetFile(src)
parts = []
for g in range(pf.metadata.num_row_groups):
    t = pf.read_row_group(g, columns=cols)
    tt = t.column('timestep_time')
    m = pc.and_(pc.greater_equal(tt, T0), pc.less_equal(tt, T1))
    t = t.filter(m)
    if t.num_rows: parts.append(t)
tab = pa.concat_tables(parts); print('rows in time range', tab.num_rows)
t = tab.column('timestep_time').to_numpy(); x = tab.column('vehicle_x').to_numpy(); y = tab.column('vehicle_y').to_numpy()
# densest box at 8:00
m8 = np.abs(t - 28800.) < 1e-6
if not m8.any(): m8 = np.abs(t - np.median(t)) < 1.01
gx = np.floor(x[m8] / CELL).astype(int); gy = np.floor(y[m8] / CELL).astype(int)
H = np.zeros((gx.max() + 1, gy.max() + 1)); np.add.at(H, (gx, gy), 1)
k = int(BOX / CELL); S = np.zeros((H.shape[0] - k + 1, H.shape[1] - k + 1))
C = H.cumsum(0).cumsum(1); C = np.pad(C, ((1, 0), (1, 0)))
S = C[k:, k:] - C[:-k, k:] - C[k:, :-k] + C[:-k, :-k]
i, j = np.unravel_index(S.argmax(), S.shape)
box = np.array([i * CELL, j * CELL, i * CELL + BOX, j * CELL + BOX]); print('box', box, 'vehicles at 8:00', S.max(), 'of', m8.sum())
keep = (x > box[0] - MARGIN) & (x < box[2] + MARGIN) & (y > box[1] - MARGIN) & (y < box[3] + MARGIN)
tab = tab.filter(pa.array(keep))
vid_d = pc.dictionary_encode(tab.column('vehicle_id')).combine_chunks()
lane_d = pc.dictionary_encode(tab.column('vehicle_lane').fill_null('')).combine_chunks()
np.savez_compressed(dst, t=tab.column('timestep_time').to_numpy().astype(np.float64),
                    vid=vid_d.indices.to_numpy().astype(np.int32),
                    x=tab.column('vehicle_x').to_numpy().astype(np.float32), y=tab.column('vehicle_y').to_numpy().astype(np.float32),
                    speed=tab.column('vehicle_speed').to_numpy().astype(np.float32),
                    lane=lane_d.indices.to_numpy().astype(np.int32), lane_names=np.array(lane_d.dictionary.to_pylist(), dtype=object),
                    lpos=tab.column('vehicle_pos').to_numpy().astype(np.float32), box=box, dt=2.0)
print('kept rows', tab.num_rows, 'vehicles', len(vid_d.dictionary))
