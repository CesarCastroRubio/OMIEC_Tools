import numpy as np
import networkx as nx
from ase.io.lammpsdata import read_lammps_data

class GroupAnalyzer:
    """
    Analyze molecular topology into chemically meaningful groups (rings + conjugated bridges)
    and compute geometric descriptors (COM, SVD vector). Can also determine inter-group bonding.
    Handles periodic unwrapping before geometry calculations and ensures consistent SVD orientation.
    """

    def __init__(self, topo_file, coord_file):
        self.topo_file = topo_file
        self.coord_file = coord_file
        self.atoms = None
        self.Z = None
        self.molID = None
        self.coords = None
        self.bonds = None
        self.cell = None
        self.G_full = None
        self.G_heavy = None
        self.groups = []
        self.ring_count = 0
        self.atom_to_group = {}
        self.group_com = {}
        self.group_vec = {}
        self.G_groups = nx.Graph()
        self.ordered_ids = []
        self.group_index_map = {}

        # Main pipeline
        self._load_data()
        self._build_graphs()
        self._identify_groups()
        self._unwrap_coordinates()
        self._compute_geometry()
        self._group_connectivity()
        self._align_group_vectors()
        self._order_groups()

    # --------------------------------------------------------------------------

    def _load_data(self):
        atoms_topo = read_lammps_data(self.topo_file, atom_style="full")
        try:
            atoms_relaxed = read_lammps_data(self.coord_file, atom_style="atomic")
        except Exception:
            atoms_relaxed = atoms_topo
            print("no MACE file found")

        atoms_topo.set_positions(atoms_relaxed.get_positions())
        self.atoms = atoms_topo
        self.symbols = atoms_topo.get_chemical_symbols()
        self.molID = atoms_topo.get_array("mol-id")
        self.coords = atoms_topo.get_positions()
        self.bonds = self._parse_bonds()
        self.cell = atoms_topo.get_cell().array

    # --------------------------------------------------------------------------
    def _parse_bonds(self):
        bonds = []
        with open(self.topo_file) as f:
            in_bonds = False
            for line in f:
                line = line.strip()
                if not line:
                    continue
                if line.startswith("Bonds"):
                    in_bonds = True
                    continue
                if in_bonds:
                    if line[0].isalpha():
                        break
                    p = line.split()
                    if len(p) >= 4:
                        a1 = int(p[2]) - 1
                        a2 = int(p[3]) - 1
                        bonds.append((a1, a2))
        return bonds

    # --------------------------------------------------------------------------
    def _build_graphs(self):
        self.G_full = nx.Graph()
        for a1, a2 in self.bonds:
            self.G_full.add_edge(a1, a2)
        self.G_heavy = nx.Graph(
            [(a1, a2) for a1, a2 in self.bonds
             if self.symbols[a1] != "H" and self.symbols[a2] != "H"]
        )

    # --------------------------------------------------------------------------
    @staticmethod
    def _sssr(G):
        cycles = nx.cycle_basis(G)
        out = []
        for c in sorted(cycles, key=len):
            s = set(c)
            if not any(s <= set(x) for x in out):
                out.append(c)
        return out

    # --------------------------------------------------------------------------
    def _identify_groups(self):
        # --- Step 1: Identify and merge fused aromatic rings ---
        rings = self._sssr(self.G_heavy)
        self.atom_to_group = {i: None for i in range(len(self.symbols))}

        overlap_graph = nx.Graph()
        for i in range(len(rings)):
            overlap_graph.add_node(i)
        for i in range(len(rings)):
            ri = set(rings[i])
            for j in range(i + 1, len(rings)):
                if len(ri & set(rings[j])) >= 2:
                    overlap_graph.add_edge(i, j)

        fused_clusters = list(nx.connected_components(overlap_graph))
        fused_rings = []
        for comp in fused_clusters:
            merged = set()
            for rid in comp:
                merged.update(rings[rid])
            fused_rings.append(sorted(list(merged)))

        self.groups = []
        gid = 0
        for ring_atoms in fused_rings:
            self.groups.append(set(ring_atoms))
            for a in ring_atoms:
                self.atom_to_group[a] = gid
            gid += 1
        self.ring_count = len(self.groups)

        # --- Step 2: Identify unassigned atoms ---
        unassigned = [a for a in range(len(self.symbols))
                      if self.symbols[a] != "H" and self.atom_to_group[a] is None]
        G_unassigned = self.G_heavy.subgraph(unassigned).copy()
        bridge_candidates = []

        # --- Step 2a: Identify single-atom bridges directly (N or C junctions) ---
        for a in range(len(self.symbols)):
            if self.symbols[a] == "H" or self.atom_to_group[a] is not None:
                continue
            heavy_neighbors = [nb for nb in self.G_heavy.neighbors(a)
                               if self.symbols[nb] != "H"]
            if len(heavy_neighbors) >= 2:
                neighbor_groups = {self.atom_to_group.get(nb) for nb in heavy_neighbors
                                   if self.atom_to_group.get(nb) is not None}
                if len(neighbor_groups) >= 2:
                    self.groups.append({a})
                    self.atom_to_group[a] = gid
                    gid += 1

        # --- Step 2b: Identify conjugated bridges (C=C, C=N, etc.) ---
        for a in range(len(self.symbols)):
            if self.atom_to_group[a] is not None or self.symbols[a] == "H":
                continue
            if self.symbols[a] not in ("C", "N", "O", "S"):
                continue
            heavy_neighbors = [nb for nb in self.G_heavy.neighbors(a)
                               if self.symbols[nb] != "H"]
            if not (1 < len(heavy_neighbors) < 4):
                continue

            chain = set()
            stack = [a]
            while stack:
                x = stack.pop()
                if x in chain or self.atom_to_group.get(x) is not None:
                    continue
                if self.symbols[x] not in ("C", "N", "O", "S"):
                    continue
                deg = self.G_heavy.degree(x)
                if not (1 < deg < 4):
                    continue
                chain.add(x)
                for nb in self.G_heavy.neighbors(x):
                    if self.atom_to_group.get(nb) is None and nb not in chain:
                        stack.append(nb)

            if not chain:
                continue

            neighbor_groups = set()
            for x in chain:
                for nb in self.G_heavy.neighbors(x):
                    g = self.atom_to_group.get(nb)
                    if g is not None:
                        neighbor_groups.add(g)

            if len(neighbor_groups) >= 2:
                self.groups.append(set(chain))
                for x in chain:
                    self.atom_to_group[x] = gid
                gid += 1

        # --- Step 3: Analyze remaining unassigned components ---
        for comp in nx.connected_components(G_unassigned):
            atoms = list(comp)
            subG = G_unassigned.subgraph(atoms)
            if len(subG) < 1 or not nx.is_forest(subG):
                continue
            degs = dict(subG.degree())
            if not all(1 < d < 4 for d in degs.values()):
                continue

            neighbor_groups = set()
            for a in atoms:
                for nb in self.G_heavy.neighbors(a):
                    g = self.atom_to_group.get(nb)
                    if g is not None:
                        neighbor_groups.add(g)

            if len(neighbor_groups) >= 2:
                bridge_candidates.append(atoms)

        # --- Step 4: Register bridges ---
        for atoms in bridge_candidates:
            for a in atoms:
                self.atom_to_group[a] = gid
            self.groups.append(set(atoms))
            gid += 1

        # --- Step 5: Final bookkeeping ---
        n_bridges = len(self.groups) - self.ring_count
        #print(f"[Identify Groups] Total: {len(self.groups)} groups "
        #      f"({self.ring_count} rings, {n_bridges} bridges).")

        unassigned_final = [a for a in range(len(self.symbols))
                            if self.symbols[a] != "H" and self.atom_to_group[a] is None]
        #if unassigned_final:
        #    print(f"[Identify Groups] Warning: {len(unassigned_final)} atoms remain unassigned.")

    # --------------------------------------------------------------------------
    def _compute_geometry(self):
        inv_cell = np.linalg.inv(self.cell.T)
        for gid, atoms in enumerate(self.groups):
            pts_idx = list(atoms)
            if gid >= self.ring_count:
                extended = set(atoms)
                for a in atoms:
                    for nb in self.G_full.neighbors(a):
                        if self.symbols[nb] != "H" and nb not in atoms:
                            extended.add(nb)
                pts_idx = list(extended)
            pts = self.coords_unwrapped[pts_idx]
            mids = self.molID[pts_idx]
            mol = np.bincount(mids).argmax()
            com = pts.mean(axis=0)
            frac = np.dot(inv_cell, com)
            frac -= np.floor(frac)
            com_wrapped = np.dot(self.cell.T, frac)
            X = pts - pts.mean(axis=0)
            _, _, Vt = np.linalg.svd(X, full_matrices=False)
            vec = Vt[-1] if len(pts) >= 3 else Vt[0]
            vec /= np.linalg.norm(vec)
            self.group_com[gid] = (mol, com_wrapped)
            self.group_vec[gid] = vec

    # --------------------------------------------------------------------------

    def _unwrap_coordinates(self):
        coords = self.coords.copy()
        inv_cell = np.linalg.inv(self.cell.T)
        for mol in np.unique(self.molID):
            idx = np.where(self.molID == mol)[0]
            if len(idx) == 0:
                continue
            visited = set()
            stack = [idx[0]]
            visited.add(idx[0])
            while stack:
                a = stack.pop()
                for nb in self.G_full.neighbors(a):
                    if nb in visited:
                        continue
                    dr = coords[nb] - coords[a]
                    frac = np.dot(inv_cell, dr)
                    frac -= np.round(frac)
                    dr_min = np.dot(self.cell.T, frac)
                    coords[nb] = coords[a] + dr_min
                    visited.add(nb)
                    stack.append(nb)
        self.coords_unwrapped = coords

    # --------------------------------------------------------------------------

    def _group_connectivity(self):
        self.G_groups = nx.Graph()
        seen_edges = set()

        for a1, a2 in self.bonds:
            g1 = self.atom_to_group.get(a1)
            g2 = self.atom_to_group.get(a2)

            if g1 is None or g2 is None or g1 == g2:
                continue

            edge = tuple(sorted((g1, g2)))
            if edge in seen_edges:
                continue

            self.G_groups.add_edge(g1, g2)
            seen_edges.add(edge)


    # --------------------------------------------------------------------------
    def _align_group_vectors(self):
        mol_groups = {}
        for gid, (mol, _) in self.group_com.items():
            mol_groups.setdefault(mol, []).append(gid)
        flipped = 0
        for mol in sorted(mol_groups.keys()):
            g_list = mol_groups[mol]
            G_sub = self.G_groups.subgraph(g_list)
            if len(G_sub) == 0:
                continue
            comps = list(nx.connected_components(G_sub))
            for comp in comps:
                sub = G_sub.subgraph(comp)
                deg = dict(sub.degree())
                terminals = [n for n, d in deg.items() if d == 1]
                start = terminals[0] if terminals else next(iter(sub.nodes))
                dfs_order = list(nx.dfs_preorder_nodes(sub, source=start))
                for i in range(len(dfs_order) - 1):
                    g1, g2 = dfs_order[i], dfs_order[i + 1]
                    v1, v2 = self.group_vec[g1], self.group_vec[g2]
                    if np.dot(v1, v2) < 0:
                        self.group_vec[g2] = -v2
                        flipped += 1
        #print(f"[Orientation Alignment] Flipped {flipped} group vectors for consistency.")

    # --------------------------------------------------------------------------




    def _order_groups(self):
        ordered_ids = []
        mol_groups = {}

        for gid, (mol, _) in self.group_com.items():
            mol_groups.setdefault(mol, []).append(gid)

        try:
            for mol in sorted(mol_groups.keys()):
                g_list = mol_groups[mol]
                G_sub = self.G_groups.subgraph(g_list).copy()

                # --- find backbone as longest simple path ---
                longest_path = []
                for n1 in G_sub.nodes():
                    lengths = nx.single_source_shortest_path_length(G_sub, n1)
                    far = max(lengths, key=lengths.get)
                    path = nx.shortest_path(G_sub, n1, far)
                    if len(path) > len(longest_path):
                        longest_path = path

                backbone = longest_path
                assigned = set(backbone)
                ordered_ids.extend(backbone)

                # --- get remaining (branch) nodes ---
                branch_nodes = [n for n in g_list if n not in assigned]
                G_branches = G_sub.subgraph(branch_nodes).copy()

                branch_comps = list(nx.connected_components(G_branches))
                branch_data = []

                for comp in branch_comps:
                    comp = list(comp)
                    attach_points = set()
                    for n in comp:
                        for nb in G_sub.neighbors(n):
                            if nb in backbone:
                                attach_points.add(nb)
                    if not attach_points:
                        continue
                    attach = max(attach_points, key=lambda x: backbone.index(x))
                    branch_data.append((backbone.index(attach), comp, attach))

                branch_data.sort(key=lambda x: x[0], reverse=True)

                for _, comp, attach in branch_data:
                    G_comp = G_branches.subgraph(comp)
                    neighbor_candidates = [n for n in comp if attach in G_sub.neighbors(n)]
                    if not neighbor_candidates:
                        continue
                    start = neighbor_candidates[0]
                    lengths = nx.single_source_shortest_path_length(G_comp, start)
                    end = max(lengths, key=lengths.get)
                    path = nx.shortest_path(G_comp, start, end)
                    for n in path:
                        if n not in assigned:
                            ordered_ids.append(n)
                            assigned.add(n)

            old_to_new = {old: new for new, old in enumerate(ordered_ids)}
            assert len(old_to_new) == len(self.groups), "Group count mismatch after reordering."

        except AssertionError:
            print("[Ordering] Warning: Group count mismatch detected. Falling back to global connectivity ordering.")

            # --- fallback for crosslinked macromolecule ---
            G_all = self.G_groups.copy()

            # find a main backbone = longest simple path in the entire graph
            longest_path = []
            for n1 in G_all.nodes():
                lengths = nx.single_source_shortest_path_length(G_all, n1)
                far = max(lengths, key=lengths.get)
                path = nx.shortest_path(G_all, n1, far)
                if len(path) > len(longest_path):
                    longest_path = path

            backbone = longest_path
            assigned = set(backbone)
            ordered_ids = list(backbone)

            # --- assign all remaining groups ---
            unassigned = [n for n in G_all.nodes() if n not in assigned]
            ordered_ids.extend(unassigned)

            # --- append any missing group IDs (guarantee full coverage) ---
            missing = [gid for gid in range(len(self.groups)) if gid not in ordered_ids]
            if missing:
                #print(f"[Ordering] Appending {len(missing)} missing groups to maintain completeness.")
                ordered_ids.extend(missing)

            old_to_new = {old: new for new, old in enumerate(ordered_ids)}

        # --- rebuild all data consistently ---
        #print(f"[Ordering] Final mapping: {len(old_to_new)} / {len(self.groups)} groups.")

        self.groups = [self.groups[o] for o in ordered_ids]
        self.group_com = {i: self.group_com[o] for i, o in enumerate(ordered_ids)}
        self.group_vec = {i: self.group_vec[o] for i, o in enumerate(ordered_ids)}

        G_new = nx.Graph()
        for g1, g2 in self.G_groups.edges():
            if g1 in old_to_new and g2 in old_to_new:
                G_new.add_edge(old_to_new[g1], old_to_new[g2])
        self.G_groups = G_new

        #print(f"[Ordering] Backbone preserved (or approximated), branches sorted/appended. Total {len(self.groups)} groups.")




    

    # --------------------------------------------------------------------------
    def get_group_count(self):
        return len(self.groups)

    def get_group_COM(self, gid):
        return self.group_com[gid][1]

    def get_group_vector(self, gid):
        return self.group_vec[gid]

    def are_groups_bonded(self, gid1, gid2):
        return self.G_groups.has_edge(gid1, gid2)

    def bonded_groups(self, gid):
        return list(self.G_groups.neighbors(gid))

    # --------------------------------------------------------------------------
    def export_xyz(self, filename="groups.xyz"):
        data = []
        for gid in range(len(self.groups)):
            mol, com = self.group_com[gid]
            vec = self.group_vec[gid]
            data.append([mol, *com, *vec])
        np.savetxt(
            filename,
            np.array(data, dtype=float),
            fmt="%.0f %.6f %.6f %.6f %.6f %.6f %.6f",
            header=f"{len(self.groups)}\nmolID com_x com_y com_z n_x n_y n_z",
            comments=""
        )


# --------------------------------------------------------------------------
if __name__ == "__main__":
    import sys
    file1=sys.argv[1]
    file2=sys.argv[2]
    GA = GroupAnalyzer(file1, file2)
    GA.export_xyz()
    #print(f"{GA.get_group_count()} groups written, ordered, and vectors aligned.")

    dot_products = [np.dot(GA.group_vec[g1], GA.group_vec[g2]) for g1, g2 in GA.G_groups.edges()]
    dot_products = np.array(dot_products)
    #print(f"Bonded SVD dot products: mean={dot_products.mean():.4f}, std={dot_products.std():.4f}")

