import argparse
import glob
import os
import re
from pipeline_pdb import Pipeline
from inverse_fold_models.proteinmpnn import ProteinMPNN
from fold_models.esmfold import ESMFold
import shutil
import torch
import esm



def main():



	# pipeline
	pipeline = Pipeline(None,None)

	# additional information
	info = {}

	paths = './output'
	# pipeline._compute_chainpdb_scores(pdbs_dir=paths,structures_dir=paths,output_dir=paths+'/output/',verbose=None
	# 					 )
	pipeline._aggregate_tmscores(scores_dir=paths+'/output/scores/',output_dir=paths+'/output/',verbose=None)



if __name__ == '__main__':
	# pdbs_dir='./output'
	# pdbs=glob.glob(os.path.join(pdbs_dir, '**_0_**.pdb'))
	# dest_dir='./output'
	# for i in pdbs:
	# 	pdb_name = i.split('/')[-1]
	# 	lens=int(i.split('/')[-1].split('.')[0].split('_')[-1])
	# 	if lens%20==0:
	# 		source_pdb = i
	# 		destination_pdb = os.path.join(dest_dir, pdb_name)
	# 		shutil.copy(source_pdb, destination_pdb)

	# dirs=os.listdir('./output')

	main()