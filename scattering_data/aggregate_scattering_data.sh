#!/bin/bash
home=$(realpath ../../../)

## collect 1D and 2D scattering data
for dir in $(ls -d $home/l4* | sort -V) $(ls -d $home/l5* | sort -V) $(ls -d $home/l6* | sort -V) $(ls -d $home/l7* | sort -V) $(ls -d $home/l8* | sort -V)
do
	label=$(echo $dir | cut -d '/' -f7)
	echo "$label"
	rsync -Pravh $dir/Sq_direct_cuda_avg_backbone_1d_avg.dat $home/Multiscale-OMIEC-Simulations/data/scattering_data/Sq_direct_cuda_avg_1d_avg_backbone_$label.dat
	rsync -Pravh $dir/Sq_direct_cuda_avg_backbone_2d_avg.dat $home/Multiscale-OMIEC-Simulations/data/scattering_data/Sq_direct_cuda_avg_2d_avg_backbone_$label.dat
done
