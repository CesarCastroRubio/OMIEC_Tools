#!/bin/bash
home=$(realpath ../../../)

## collect 3D conformation
for dir in $(ls -d $home/l4* | sort -V) $(ls -d $home/l5* | sort -V) $(ls -d $home/l6* | sort -V) $(ls -d $home/l7* | sort -V) $(ls -d $home/l8* | sort -V)
do
	label=$(echo $dir | cut -d '/' -f7)
	echo "$label"
	rsync -Pravh $dir/A1/equilibrated.data $home/Multiscale-OMIEC-Simulations/data/snapshots/equilibrated_$label.data
	rsync -Pravh $dir/A1/MACE_equilibrated.data $home/Multiscale-OMIEC-Simulations/data/snapshots/MACE_equilibrated_$label.data
done

## collect 1D conformation
for dir in $(ls -d $home/l3* | sort -V) 
do
	label=$(echo $dir | cut -d '/' -f7)
	echo "$label"
	rsync -Pravh $dir/minimized_2.data $home/Multiscale-OMIEC-Simulations/data/snapshots/minimized_2_$label.data
done
