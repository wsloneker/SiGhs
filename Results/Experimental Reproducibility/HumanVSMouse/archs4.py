import archs4py as a4
def handle_download(species):
    file_path = a4.download.counts(species, path="", version="latest")
def handle_data(species, rt=50, st=0.02, det=True, agg=True, N=100):
    file = f"{species}_gene_v2.latest.h5"
    # meta_counts = a4.data.meta(file, remove_sc=True)
    rand_counts = a4.data.rand(file, N, remove_sc=True)
    print(rand_counts)
    filtered_exp = a4.utils.filter_genes(rand_counts, readThreshold=rt, sampleThreshold=st, 
                                            deterministic=det, aggregate=agg)
    return filtered_exp
for spec in ['human', 'mouse']:
    if spec != 'human':
        handle_download(spec)
    exp = handle_data(spec)
    print(exp, exp.shape)
    