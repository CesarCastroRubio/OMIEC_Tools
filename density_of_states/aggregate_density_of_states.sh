#!/bin/bash
home=$(realpath ../../../)
echo $home
avg_columns="awk -f $(realpath ~/bin/APTCGK/bin/analysis_code/awk/avg_columns.awk)"

## collect dos

echo "Polymer,Fermi_Level,Volume,Density" > $home/Multiscale-OMIEC-Simulations/data/density_of_states/dos_data_ob3.csv
for dir in $home/l0_p1 $(ls -d $home/l4* | sort -V) $(ls -d $home/l5* | sort -V) $(ls -d $home/l6* | sort -V) $(ls -d $home/l7* | sort -V) $(ls -d $home/l8* | sort -V)
do
	label=$(echo $dir | cut -d '/' -f7)
	mkdir -p $home/Multiscale-OMIEC-Simulations/data/density_of_states/"$label"_ob3
	echo $label
	ef=$($avg_columns $dir/capacitance/ef_values.dat | awk '{print $2}')
	volume=$($avg_columns $dir/capacitance/volume.dat | awk '{print $2}')
	density=$($avg_columns $dir/capacitance/density.dat | awk '{print $2}')
	echo "$label,$ef,$volume,$density" >> $home/Multiscale-OMIEC-Simulations/data/density_of_states/dos_data_ob3.csv
	rsync -Pravh $dir/capacitance/dos*.out $home/Multiscale-OMIEC-Simulations/data/density_of_states/"$label"_ob3/
done
