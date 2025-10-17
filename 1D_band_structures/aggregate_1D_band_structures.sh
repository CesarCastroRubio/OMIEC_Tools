#!/bin/bash
home=$(realpath ../../../)
avg_columns="awk -f $(realpath ~/bin/APTCGK/bin/analysis_code/awk/avg_columns.awk)"

## collect through_bond descriptors

echo "Label,SMILES,e_gap,HOMO,LUMO,e2,e3,e4,e5,e6,e7,e8,t1,t2,t3,t4,t" > $home/Multiscale-OMIEC-Simulations/data/1D_band_structures/through_bond_descriptor.csv

for dir in $(ls -d $home/l1* | sort -V) $(ls -d $home/l2* | sort -V) $(ls -d $home/l3* | sort -V)
do
	label=$(echo $dir | cut -d '/' -f7)
	tail -1 $dir/through_bond_descriptors.csv | tr -d '\r' | awk -v label=$label '{print label","$1}' >> $home/Multiscale-OMIEC-Simulations/data/1D_band_structures/through_bond_descriptor.csv

	rsync -Pravh $dir/bands.dat $home/Multiscale-OMIEC-Simulations/data/1D_band_structures/bands_$label.dat
done
