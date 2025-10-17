#!/bin/bash
## collect network
home=$(realpath ../../../)
avg_columns="awk -f $(realpath ~/bin/APTCGK/bin/analysis_code/awk/avg_columns.awk)"
echo $home

echo "label,Mean_Strength_Bond,Mean_Strength_Nonbond,Algebraic_Connectivity,Inverse_Kirchhoff_Index,Estrada_Index,Entropy_of_Weights_bond,Entropy_of_Weights_nonbond,Density" > $home/Multiscale-OMIEC-Simulations/data/network_analysis/network_analysis.csv
for dir in $home/l5_p{1,2,3,4} $home/l4_p{1,2,3,4,5,6,7} $home/l6_p{1,2,3,4,5,6,7,8,9} $home/l7_p{1,2,3,4,5,6} $home/l8_p{1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17}
do
	label=$(echo $dir | cut -d '/' -f7)
	echo $label
	metrics=$(tail -1 $dir/capacitance/network_avg.csv)
	density=$($avg_columns $dir/capacitance/density.dat | awk '{print $2}')
	echo "$label,$metrics,$density" >> $home/Multiscale-OMIEC-Simulations/data/network_analysis/network_analysis.csv
done
