import pandas as pd
from rdkit import Chem
from rdkit.Chem import Draw
from openpyxl import Workbook
from openpyxl.drawing.image import Image as XLImage
from openpyxl.utils.dataframe import dataframe_to_rows
from pathlib import Path
from io import BytesIO
from PIL import Image

df = pd.read_csv('through_bond_descriptor.csv')

output_file = 'molecules_with_images.xlsx'
temp_img_dir = Path('temp_mol_imgs')
temp_img_dir.mkdir(exist_ok=True)

def smiles_to_image_file(smiles, idx):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    img = Draw.MolToImage(mol, size=(200, 200))
    img_path = temp_img_dir / f'mol_{idx:05d}.png'
    img.save(img_path)
    return img_path

# Generate images and collect file paths
image_paths = [smiles_to_image_file(smi, i) for i, smi in enumerate(df['SMILES'])]

# Create Excel workbook
wb = Workbook()
ws = wb.active
ws.title = 'Molecule Images'

# Write headers
ws.append(df.columns.tolist())

# Write rows with images
for i, (idx, row) in enumerate(df.iterrows(), start=2):
    for col_idx, val in enumerate(row, start=1):
        if df.columns[col_idx - 1] == 'SMILES':
            img_path = image_paths[idx]
            if img_path and img_path.exists():
                img = XLImage(str(img_path))
                img.width, img.height = 100, 100
                ws.row_dimensions[i].height = 80
                ws.column_dimensions['B'].width = 18
                ws.add_image(img, f'B{i}')
            else:
                ws.cell(row=i, column=col_idx, value='Invalid SMILES')
        else:
            ws.cell(row=i, column=col_idx, value=val)

wb.save(output_file)
