"""
Collection of LMDB utility functions used during Dataset creation.
"""

import lmdb
import subprocess

def flush_batch(env, keys, datas, logger):
    # Flush the batch and commit to the LMDB
    while True:
        try:
            with env.begin(write=True) as txn:
                for k, d in zip(keys, datas):
                    txn.put(k, d)
            break
        except lmdb.MapFullError:
            logger.warning("Map Full Error: Expanding Map Size...")
            grow_mapsize(env=env)


def grow_mapsize(env):
    # Grow mapsize of LMDB.
    info = env.info()
    stat = env.stat()
    page_size = stat['psize']
    current_size = info['map_size']
    used_bytes = info['last_pgno'] * page_size
    new_size = int(max(current_size * 2, used_bytes * 1.1))
    env.set_mapsize(new_size)


def mark_lmdb_sparse(env, path):
    # Marks the LMDB DB as sparse it doesn't blow up storage, especially on Windows.
    # Force-create the file with a tiny write
    txn = env.begin(write=True)
    txn.put(b'__init__', b'1')
    txn.commit()

    # Mark it sparse on NTFS
    subprocess.check_call(['fsutil', 'sparse', 'setflag', path])

    # Delete the dummy key
    txn = env.begin(write=True)
    txn.delete(b'__init__')
    txn.commit()