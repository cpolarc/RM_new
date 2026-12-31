"""A competition road fragment in metres, with +Y downfield and +Z up.

The RMUC 2027 rules (chapter 4) inform the surfaces and selected dimensions.
The layout is rearranged for the camera traverse. This is neither a field
survey nor a reconstruction of the entire 28 m x 15 m battlefield.
"""

from math import cos, hypot, pi, radians, sin, tan


# Linear RGB, roughness, metallic. All team accents are passive paint.
_MATERIALS = {
    "PVC": ((0.160, 0.164, 0.169), 0.69, 0),
    "apron": ((0.056, 0.060, 0.067), 0.74, 0),
    "joint": ((0.078, 0.083, 0.088), 0.81, 0),
    "white": ((0.69, 0.70, 0.68), 0.58, 0),
    "red": ((0.61, 0.024, 0.018), 0.49, 0.06),
    "blue": ((0.022, 0.083, 0.60), 0.49, 0.06),
    "kerb": ((0.245, 0.236, 0.206), 0.64, 0.09),
    "alloy": ((0.34, 0.37, 0.40), 0.36, 0.77),
    "steel": ((0.053, 0.061, 0.073), 0.39, 0.54),
    "black": ((0.017, 0.020, 0.025), 0.52, 0.28),
    "drape": ((0.032, 0.039, 0.051), 0.89, 0),
}


def _finish(name):
    import bpy

    rgb, roughness, metallic = _MATERIALS[name]
    material = bpy.data.materials.new("Field / " + name)
    material.use_nodes = True
    material.diffuse_color = (*rgb, 1)
    nodes, links = material.node_tree.nodes, material.node_tree.links
    shader = nodes.get("Principled BSDF")
    shader.inputs["Base Color"].default_value = (*rgb, 1)
    shader.inputs["Roughness"].default_value = roughness
    shader.inputs["Metallic"].default_value = metallic
    if name in {"PVC", "apron", "kerb"}:
        # Metre-scale wear and fine grain, with no geometric displacement.
        coords = nodes.new("ShaderNodeTexCoord")
        wear = nodes.new("ShaderNodeTexNoise")
        wear.inputs["Scale"].default_value = 3.7
        wear.inputs["Detail"].default_value = 4
        ramp = nodes.new("ShaderNodeValToRGB")
        for element, factor in zip(ramp.color_ramp.elements, (0.54, 1.46)):
            element.color = (*(c * factor for c in rgb), 1)
        grain = nodes.new("ShaderNodeTexNoise")
        grain.inputs["Scale"].default_value = 110
        grain.inputs["Detail"].default_value = 1
        bump = nodes.new("ShaderNodeBump")
        bump.inputs["Distance"].default_value = 0.0006
        bump.inputs["Strength"].default_value = 0.28
        links.new(coords.outputs["Object"], wear.inputs["Vector"])
        links.new(wear.outputs["Fac"], ramp.inputs["Fac"])
        links.new(ramp.outputs["Color"], shader.inputs["Base Color"])
        links.new(coords.outputs["Object"], grain.inputs["Vector"])
        links.new(grain.outputs["Fac"], bump.inputs["Height"])
        links.new(bump.outputs["Normal"], shader.inputs["Normal"])
    return material


class _Batch:
    """Keep the static meshes independent of Blender for clearance checks."""

    def __init__(self):
        self.vertices = []
        self.faces = []
        self.slots = {}
        self.indices = []

    def _face(self, material, indices):
        self.faces.append(tuple(indices))
        self.indices.append(self.slots.setdefault(material, len(self.slots)))

    def _prism(self, mat, bottom, top):
        start = len(self.vertices)
        count = len(bottom)
        self.vertices.extend(bottom)
        self.vertices.extend(top)
        self._face(mat, reversed(range(start, start + count)))
        self._face(mat, range(start + count, start + 2 * count))
        for i in range(count):
            a, b = start + i, start + (i + 1) % count
            self._face(mat, (a, b, b + count, a + count))

    def slab(self, mat, x, width, y0, y1, base, front, rear=None):
        """Horizontal or sloping deck with an optional raised rear edge."""
        rear = front if rear is None else rear
        left, right = x - width / 2, x + width / 2
        top = [(left, y0, front), (right, y0, front), (right, y1, rear), (left, y1, rear)]
        self._prism(mat, [(x, y, base) for x, y, _ in top], top)

    def plate(self, mat, y, thickness, outline):
        """Extrude a counterclockwise XZ profile toward the camera."""
        self._prism(mat, [(x, y + thickness, z) for x, z in outline],
                    [(x, y, z) for x, z in outline])

    def paint(self, mat, width, points):
        """A mitred strip following a planar path on the playing surface."""
        normals = []
        for (x, y, _), (u, v, _) in zip(points, points[1:]):
            length = hypot(u - x, v - y)
            normals.append(((y - v) / length, (u - x) / length))
        for i, (x, y, z) in enumerate(points):
            a, b = normals[max(i - 1, 0)]
            c, d = normals[min(i, len(normals) - 1)]
            k = width / (2 * (1 + a * c + b * d))
            dx, dy = k * (a + c), k * (b + d)
            j = len(self.vertices)
            self.vertices.extend(((x - dx, y - dy, z), (x + dx, y + dy, z)))
            if i:
                self._face(mat, (j - 2, j, j + 1, j - 1))

    def link(self, collection, name, materials, bevel):
        import bpy

        mesh = bpy.data.meshes.new("Field / " + name)
        mesh.from_pydata(self.vertices, [], self.faces)
        for mat in self.slots:
            mesh.materials.append(materials[mat])
        mesh.polygons.foreach_set("material_index", self.indices)
        mesh.update()
        obj = bpy.data.objects.new(mesh.name, mesh)
        collection.objects.link(obj)
        if bevel:
            edge = obj.modifiers.new("Edge radius", "BEVEL")
            edge.width = bevel
            edge.segments = 2


def _road():
    floor = _Batch()
    floor.slab("PVC", 0, 4.56, -1.2, 12.8, -0.08, 0)
    for side, team in ((-1, "red"), (1, "blue")):
        floor.slab("apron", side * 4.89, 5.22, -1.2, 12.8, -0.08, 0)
        # Asymmetric, broken field boundaries based on Figs. 4-2 and 4-27.
        offset = 0 if side < 0 else 1.65
        edge = [(1.34, -0.9), (1.34, 1.9 + offset), (2.12, 3.2 + offset),
                (2.12, 6.48 + offset), (1.56, 7.4 + offset), (1.56, 9.5)]
        floor.paint(team, 0.044, [(side*x, y, 0.0004) for x, y in edge])
        for path in (((0.78, 0.15), (0.78, 2.17 + offset), (1.41, 3.22 + offset)),
                     ((1.56, 3.88 + offset), (1.56, 5.62 + offset),
                      (1.02, 6.49 + offset), (1.02, 7.02 + offset))):
            floor.paint("white", 0.039, [(side*x, y, 0.0004) for x, y in path])
        x, y = side*1.55, 3.55 + offset
        floor.paint("white", 0.075, [(x - 0.115, y, 0.0004), (x, y, 0.0004),
                                      (x, y + 0.15, 0.0004)])
    for x in (-1.14, 0.37, 1.8):
        floor.paint("joint", 0.004, [(x, -1.2, 0.0001), (x, 12.8, 0.0001)])
    for y in (0.48, 2.31, 4.14, 5.97, 7.8, 9.63, 11.46):
        floor.paint("joint", 0.004, [(-2.28, y, 0.0002), (2.28, y, 0.0002)])
    return floor


def _terrain():
    deck = _Batch()
    # Left: a 15-degree approach and ten undulations with 240 mm pitch
    # and 70 mm peak height (Figs. 4-35 to 4-37).
    start = 4.55 - 0.20 / tan(radians(15))
    deck.slab("PVC", -3.44, 2.09, start, 4.55, -0.01, 0, 0.20)
    profile = [(4.55 + 0.03*i, 0.20 + 0.035*(1 - cos(i*pi/4))) for i in range(81)]
    for (y0, z0), (y1, z1) in zip(profile, profile[1:]):
        deck.slab("PVC", -3.44, 2.09, y0, y1, -0.01, z0, z1)
    deck.slab("PVC", -3.44, 2.09, 6.95, 8.49, -0.01, 0.20)
    deck.slab("kerb", -4.56, 0.15, 4.55, 8.49, 0, 0.34)
    deck.paint("red", 0.05, [(-4.36, 7, 0.201), (-4.36, 8.26, 0.201), (-2.6, 8.26, 0.201)])

    # Right: a raised spur with an 11-degree approach, chamfered curbs
    # and an 800 mm clear passage under a 350 mm metal strip (Fig. 4-38).
    start = 6.15 - 0.20 / tan(radians(11))
    deck.slab("PVC", 3.56, 2.46, start, 6.15, -0.01, 0, 0.20)
    deck.slab("PVC", 3.56, 2.46, 6.15, 11.3, -0.01, 0.20)
    deck.paint("blue", 0.044, [(2.50, start, 0.001), (2.50, 6.15, 0.201),
                               (2.50, 7.03, 0.201), (3.05, 7.58, 0.201)])
    for x in (3.22, 4.18):
        deck.slab("kerb", x, 0.16, 7.75, 8.0, 0.20, 0.265, 0.40)
        deck.slab("kerb", x, 0.16, 8.0, 10.4, 0.20, 0.40)
        deck.slab("kerb", x, 0.16, 10.4, 10.65, 0.20, 0.40, 0.265)
        deck.slab("kerb", x, 0.16, 9.04, 9.39, 0.40, 0.45)
    deck.slab("alloy", 3.70, 1.12, 9.04, 9.39, 0.45, 0.47)
    for y in (8.24, 10.14):
        deck.paint("white", 0.045, [(3.36, y, 0.201), (4.04, y, 0.201)])
    # The 12-degree high-ground entrance (Fig. 4-27) clears the largest base.
    start = 10.14 - 0.30 / tan(radians(12))
    deck.slab("kerb", -2.50, 3.38, start, 10.14, -0.01, 0, 0.30)
    deck.slab("kerb", -2.50, 3.38, 10.14, 12.56, -0.01, 0.30)
    deck.paint("red", 0.045, [(-3.87, start, 0.001), (-3.87, 10.14, 0.301),
                              (-3.87, 11.6, 0.301)])
    return deck


def _mechanism():
    """Distant, stationary silhouette of the paired five-arm mechanism."""
    frame = _Batch()
    cx, cy, cz = -2.5, 11.64, 2.6
    frame.slab("steel", cx, 2.64, 11.15, 12.03, 0.30, 0.49)
    frame.slab("black", cx, 2.34, 11.48, 11.77, 2.50, 2.69)
    frame.slab("steel", cx, 0.37, 11.41, 11.84, 0.49, 1.18)
    for side in (-1, 1):
        x = cx + side * 1.14
        frame.slab("black", x, 0.17, 11.42, 11.84, 0.49, 2.83)
        frame.slab("steel", x, 0.25, 11.36, 11.90, 0.49, 0.73)
        frame.slab("steel", x + side * 0.31, 0.59, 11.38, 11.86, 1.40, 1.49)
    # Fig. 4-31: five arms at 72 degrees on a 1.4 m pitch circle.
    for face_y, accent, phase in ((cy - 0.36, "red", 36), (cy + 0.22, "blue", 0)):
        for i in range(5):
            theta = radians(72*i + phase)
            c, s = cos(theta), sin(theta)

            def point(x, z):
                return cx + c*x - s*z, cz + s*x + c*z

            for x, width, mat in ((0, 0.032, accent), (-0.112, 0.044, "steel"),
                                  (0.112, 0.044, "steel")):
                outline = [point(x - width/2, 0.08), point(x + width/2, 0.08),
                           point(x + width/2, 0.70), point(x - width/2, 0.70)]
                frame.plate(mat, face_y, 0.078, outline)
            for radius, mat, depth in ((0.195, "steel", 0.03), (0.164, accent, 0.05),
                                       (0.150, "black", 0.06)):
                ring = [point(radius*cos(j*pi/10), 0.70 + radius*sin(j*pi/10))
                        for j in range(20)]
                frame.plate(mat, face_y - depth, depth + 0.008, ring)
        hub = [(cx + 0.205*cos(j*pi/6), cz + 0.205*sin(j*pi/6)) for j in range(12)]
        frame.plate("black", face_y - 0.045, 0.16, hub)
    return frame


def _perimeter():
    surround = _Batch()
    # Black steel barrier, 2.4 m to its top. Behind it the event hall and
    # truss uprights are visible across the upper part of the camera view.
    surround.slab("black", 0, 15.0, 12.8, 12.87, 0, 2.4)
    surround.slab("steel", 0, 15.0, 12.69, 12.80, 0, 0.38)
    surround.slab("steel", 0, 15.0, 12.70, 12.80, 2.31, 2.4)
    surround.slab("drape", 0, 25, 14.1, 14.16, 0, 6.5)
    for side, team in ((-1, "red"), (1, "blue")):
        surround.slab("black", side*7.55, 0.10, -1.2, 12.8, 0, 2.4)
        surround.slab("drape", side*8.6, 0.10, -1.2, 14.10, 0, 6.5)
        surround.slab(team, side*4.03, 6.72, 12.675, 12.69, 0.265, 0.311)
    for x in (-6.90, -5.42, -3.86, -1.04, 1.68, 3.92, 5.55, 6.99):
        surround.slab("steel", x, 0.08, 12.73, 12.8, 0.38, 2.31)
    for x in (-5.42, -1.04, 3.92, 6.99):
        for dx in (-0.21, 0.21):
            surround.slab("steel", x + dx, 0.065, 13.22, 13.52, 0, 5.2)
        for i in range(5):
            z = 2.33 + i*0.55
            dx = 0.21 * (-1)**i
            surround.plate("steel", 13.25, 0.065,
                           [(x-dx-0.023, z), (x-dx+0.023, z),
                            (x+dx+0.023, z+0.55), (x+dx-0.023, z+0.55)])
    # Off-centre reinforced service opening in the steel perimeter.
    surround.slab("steel", 2.56, 1.42, 12.64, 12.80, 0.38, 2.06)
    for x in (2.23, 2.89):
        surround.slab("black", x, 0.63, 12.61, 12.64, 0.38, 1.99)
    return surround


def _geometry():
    yield "Playing surface", _road(), 0
    yield "Road obstacles", _terrain(), 0
    yield "Energy mechanism", _mechanism(), 0.003
    yield "Perimeter", _perimeter(), 0.004


def build_arena():
    """Add the competition scene fragment without modifying the camera or lights."""
    import bpy

    arena = bpy.data.collections.new("Competition road")
    bpy.context.scene.collection.children.link(arena)
    materials = {name: _finish(name) for name in _MATERIALS}
    for name, batch, bevel in _geometry():
        batch.link(arena, name, materials, bevel)
    return arena


if __name__ == "__main__":
    build_arena()
