#!/bin/bash
home=$(realpath ../../../)
echo $home
avg_columns="awk -f $(realpath ~/bin/APTCGK/bin/analysis_code/awk/avg_columns.awk)"

## collect dos

echo "Polymer,Fermi_Level,Volume,Density" > $home/Multiscale-OMIEC-Simulations/data/density_of_states/dos_data_b3lyp.csv
for dir in $home/l5_p{1,2,3,4} $home/l4_p{1,2,3,4,5,6,7} $home/l6_p{1,2,3,4,5,6,7,8,9} $home/l7_p{1,2,3,4,5,6} $home/l8_p{1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17}
do
	label=$(echo $dir | cut -d '/' -f7)
	mkdir -p $home/Multiscale-OMIEC-Simulations/data/density_of_states/"$label"_b3lyp
	echo $label
	ef=$($avg_columns $dir/capacitance/ef_values.dat | awk '{print $2}')
	volume=$($avg_columns $dir/capacitance/volume.dat | awk '{print $2}')
	density=$($avg_columns $dir/capacitance/density.dat | awk '{print $2}')
	echo "$label,$ef,$volume,$density" >> $home/Multiscale-OMIEC-Simulations/data/density_of_states/dos_data_b3lyp.csv
	rsync -Pravh $dir/capacitance/dos.out $home/Multiscale-OMIEC-Simulations/data/density_of_states/"$label"_b3lyp/
	rsync -Pravh $dir/capacitance/dos*[a-z]*.out $home/Multiscale-OMIEC-Simulations/data/density_of_states/"$label"_b3lyp/
done
