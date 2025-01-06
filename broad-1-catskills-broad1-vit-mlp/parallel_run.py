from tqdm import tqdm
from multiprocessing import cpu_count, Pool

def parallel_run(function, inputs):
    # debug
    for x in inputs:
        print("running", function, x)
        function(x)
        quit()
    return

    # real thing
    num_cores = cpu_count()    
    with Pool(processes=num_cores) as pool:
        _ = list(pool.imap(function, tqdm(inputs)))
