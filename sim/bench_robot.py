"""Original four-sided competition robot. The caller adds the measured panels.

The local origin is on the floor. The front is -Y. Part dimensions below use
millimetres and the mesh boundary converts them to Blender metres.
"""
from math import cos, pi, radians, sin, sqrt, tau

import bpy
from mathutils import Vector

from .geometry import axes
from .bench_path import CAR_PANELS as PANEL_POSES


X, Y, Z = Vector((1, 0, 0)), Vector((0, 1, 0)), Vector((0, 0, 1))
SIDES = (-1, 1)
_WHEEL_Y = (-120, 142)


def _materials(blue):
    team = (.009, .108, .52) if blue else (.56, .021, .009)
    specs = {
        'team': (team, .32, .31),
        'alloy': ((.39, .44, .51), .78, .35),
        'steel': ((.31, .34, .37), .89, .22),
        'slate': ((.085, .105, .135), .58, .35),
        'black': ((.024, .030, .039), .46, .31),
        'rubber': ((.015, .017, .020), .0, .64),
        'socket': ((.004, .005, .008), .09, .46),
        'optic': ((.009, .033, .052), .51, .10),
        'copper': ((.54, .16, .024), .49, .35),
        'cable': ((.012, .014, .019), .08, .41),
    }
    materials = {}
    for name, (rgb, metal, rough) in specs.items():
        material = bpy.data.materials.new('Bench ' + name)
        if not material.use_nodes:
            material.use_nodes = True
        material.diffuse_color = (*rgb, 1)
        sockets = material.node_tree.nodes['Principled BSDF'].inputs
        sockets['Base Color'].default_value = (*rgb, 1)
        sockets['Metallic'].default_value = metal
        sockets['Roughness'].default_value = rough
        materials[name] = material
    return materials


def _basis(direction, across=None):
    normal = Vector(direction).normalized()
    if across is None:
        across = (Y if abs(normal.y) < .99 else Z).cross(normal).normalized()
    return across, normal.cross(across), normal


class _Part:
    """Batch closed solids by rigid subassembly to keep the scene graph small."""

    def __init__(self):
        self.verts, self.faces, self.slots, self.smooth = [], [], [], []

    def _face(self, vertices, material, smooth=False):
        self.faces.append(vertices)
        self.slots.append(material)
        self.smooth.append(smooth)

    def _loft(self, rings, material, smooth=False):
        previous = None
        for ring in rings:
            start = len(self.verts)
            self.verts.extend(tuple(p * .001) for p in ring)
            current = list(range(start, len(self.verts)))
            if previous is None:
                self._face(current[::-1], material)
            else:
                for i in range(len(current)):
                    self._face((previous[i-1], previous[i], current[i], current[i-1]),
                               material, smooth)
            previous = current
        self._face(previous, material)

    def plate(self, at, dims, mat, clip=2, bevel=.65, axis=Z, across=None):
        """Cut corners and two edge breaks on a folded panel or extrusion."""
        x, y, z = _basis(axis, across)
        a, b, c = (v / 2 for v in dims)
        clip = min(clip, .85 * min(a, b))
        edge = min(bevel, c * .72, clip * .8)
        origin = Vector(at)

        def rim(h, inset):
            u, v, k = a-inset, b-inset, clip-.586*inset
            corners = ((u-k, -v), (u, -v+k), (u, v-k), (u-k, v),
                       (-u+k, v), (-u, v-k), (-u, -v+k), (-u+k, -v))
            return [origin + u*x + v*y + h*z for u, v in corners]

        self._loft([rim(-c, edge), rim(-c+edge, 0), rim(c-edge, 0), rim(c, edge)], mat)

    def rail(self, a, b, width, depth, mat, clip=1.6):
        a, b = Vector(a), Vector(b)
        self.plate((a+b)/2, (width, depth, (b-a).length), mat, clip, axis=b-a)

    def turned(self, at, axis, profile, mat, n=20, smooth=True, across=None):
        """Revolve a sequence of (axial position, radius) pairs."""
        u, v, w = _basis(axis, across)
        center = Vector(at)
        spokes = [u*cos(tau*i/n) + v*sin(tau*i/n) for i in range(n)]
        self._loft(([center + d*w + r*p for p in spokes] for d, r in profile), mat, smooth)

    def shaft(self, at, axis, r, length, mat, n=16):
        self.turned(at, axis, [(-length/2, r), (length/2, r)], mat, n)

    def screw(self, at, axis, r=3.2):
        """Socket cap and dark Allen recess, anchored at the mounting surface."""
        self.turned(at, axis, [(-.25, r), (.52*r, r), (.66*r, r*.85)], 'steel', 10)
        self.turned(at, axis, [(.62*r, .47*r), (.67*r, .47*r)], 'socket', 6, False)

    def cable(self, controls, r, mat='cable'):
        """Cubic cable run between two glands, with parallel-transported rings."""
        a, b, c, d = map(Vector, controls)
        u = _basis(b-a)[0]
        rings = []
        for i in range(17):
            t = i/16
            s = 1-t
            p = a*s**3 + b*(3*s*s*t) + c*(3*s*t*t) + d*t**3
            tangent = ((b-a)*s*s + (c-b)*(2*s*t) + (d-c)*t*t).normalized()
            v = tangent.cross(u).normalized()
            u = v.cross(tangent)
            rings.append([p + r*(u*cos(j*pi/4) + v*sin(j*pi/4)) for j in range(8)])
        self._loft(rings, mat, True)

    def mesh(self, name, palette):
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(self.verts, [], self.faces)
        names = list(dict.fromkeys(self.slots))
        for material in names:
            mesh.materials.append(palette[material])
        mesh.polygons.foreach_set('material_index', [names.index(m) for m in self.slots])
        mesh.polygons.foreach_set('use_smooth', self.smooth)
        mesh.update()
        return mesh


def _wheel(hand):
    """Ten 45° barrel rollers. The other diagonal shares this wheel mesh."""
    w = _Part()
    hub = Vector((0, 0, 0))
    w.turned(hub, X, [(-38, 21), (-35, 24), (26, 24), (31, 21), (32, 17)], 'slate', 32)
    w.shaft((32, 0, 0), X, 15, 3, 'steel', 24)
    w.shaft((34, 0, 0), X, 10, 3, 'black')
    w.screw((35.5, 0, 0), X, 6)
    for side in SIDES:
        w.shaft((side*26, 0, 0), X, 38, 6, 'black', 32)
        w.shaft((side*29, 0, 0), X, 34, 1.8, 'team', 32)
        w.shaft((side*30, 0, 0), X, 29, 1.7, 'slate', 32)
    # Taper the shoulders clear of the two spoke plates as the rollers turn.
    profile = [(-27, 7.5)]
    profile.extend((d, sqrt(82**2 - .5*d*d) - 69) for d in (-22, -12, 0, 12, 22))
    profile.append((27, 7.5))
    for i in range(10):
        angle = tau*i/10
        radial = sin(angle)*Y - cos(angle)*Z
        tangent = cos(angle)*Y + sin(angle)*Z
        axis = X + hand*tangent
        # Start each polygon on the radial line for a uniform 82 mm sweep.
        w.turned(69*radial, axis, profile, 'rubber', 16, across=radial)
        w.shaft(69*radial, axis, 3.5, 84, 'steel', 10)
        for side in SIDES:
            pin = 69*radial + side*28.5*axis
            inner = 32*radial + side*28.5*X + side*hand*9*tangent
            w.rail(inner, pin, 6, 13, 'slate')
            w.shaft(pin, X, 6.5, 6.5, 'slate', 14)
            w.screw(pin + side*3.25*X, side*X, 4)
        if i % 2 == 0:
            w.screw(31*X + 25*radial, X, 2.8)
    return w


def _fenders():
    """Rolled upper wheel guards, with separate hem, tread stripe and mounts."""
    m = _Part()

    def arc(center, width, radius, thickness, mat):
        half = width/2
        hem = min(1.3, thickness*.4)
        shape = [(-half+hem, 0), (-half, hem), (-half, thickness-hem),
                 (-half+hem, thickness), (half-hem, thickness), (half, thickness-hem),
                 (half, hem), (half-hem, 0)]
        rings = []
        for k in range(-6, 7):
            angle = radians(k*7.25)
            radial = sin(angle)*Y + cos(angle)*Z
            rings.append([center + u*X + (radius+r)*radial for u, r in shape])
        m._loft(rings, mat)

    for side in SIDES:
        for y in _WHEEL_Y:
            center = Vector((side*220, y, 82))
            arc(center, 70, 90, 4, 'slate')
            arc(center+side*33*X, 7, 88, 7, 'black')
            arc(center+side*21*X, 7, 93.5, 1.5, 'team')
            # Inside the wheel envelope the upper cantilever stays above r=85.
            m.plate((side*166, y, 148), (12, 36, 42), 'black', 4)
            m.plate((side*182, y, 171.5), (44, 28, 6), 'alloy', 5)
            m.screw((side*166, y, 174.5), Z, 4)
            for offset in (-9, 9):
                m.screw((side*194, y+offset, 175.3), Z)
    return m


def _chassis():
    m = _Part()
    # Sandwich tray, folded nose and the sprung rubber end stops.
    m.plate((0, 18, 46), (305, 408, 5), 'slate', 24)
    m.plate((0, 18, 122), (352, 414, 5), 'alloy', 31)
    m.plate((0, 18, 126), (347, 409, 3), 'black', 30)
    m.plate((0, -184, 84), (269, 77, 5), 'slate', 10, axis=-Y)
    m.plate((0, -188, 84), (161, 54, 6), 'socket', 9, axis=-Y)
    for z in range(62, 111, 9):
        m.plate((0, -192, z), (148, 4, 6), 'black', axis=-Y)
    for y in (-190, 235):
        m.plate((0, y, 50), (275, 14, 19), 'black', 5)
        for s in SIDES:
            m.plate((108*s, y, 49), (48, 26, 27), 'rubber', 9)
    m.plate((0, 220, 85), (275, 12, 76), 'slate', 4)
    m.plate((0, 228, 73), (202, 8, 43), 'black', 3)
    m.plate((0, 228, 105), (176, 19, 6), 'socket', 6, axis=Y)
    for i in range(-9, 10):
        m.plate((i*9, 232, 105), (4, 13, 5), 'slate', 1.6, axis=Y)
    m.plate((0, 0, 83.5), (143, 325, 70), 'rubber', 10)
    for s in SIDES:
        m.plate((s*108, -188, 88), (38, 53, 5), 'team', 7, axis=-Y)
        for z in (72, 104):
            m.screw((s*108, -190.5, z), -Y, 4)
        m.plate((s*139, 15, 113), (32, 367, 15), 'black', 5)
        m.plate((s*157, 13, 117), (9, 356, 7), 'team')
        for y in (-52, 68):
            m.plate((s*144, y, 79), (13, 29, 65), 'alloy')
            m.screw((s*150.5, y, 71), s*X)
        # Each shaft has a flanged gearbox and a motor saddle.
        for y in _WHEEL_Y:
            pivot = Vector((0, y, 82))
            m.turned(pivot, s*X, [(76, 24), (81, 29), (134, 29), (140, 25)], 'black')
            m.shaft((s*91, y, 82), X, 29.5, 5, 'copper')
            m.shaft((s*145, y, 82), X, 27, 22, 'alloy')
            m.plate((s*158, y, 84), (75, 69, 7), 'slate', 11, axis=X)
            m.shaft((s*165, y, 82), X, 22, 8, 'team')
            m.shaft((s*176, y, 82), X, 14, 18, 'steel')
            for dy in (-25, 25):
                for z in (59, 106):
                    m.screw((s*161.5, y+dy, z), s*X)
        for y in (-132, -54, 68, 142):
            m.screw((s*147, y, 127.5), Z, 4)
    return m


def _carrier(index):
    """Twin folded side rails with compliant end pads on the panel's local plane."""
    m = _Part()
    frame, origin = axes(PANEL_POSES[index])
    right, up, normal = (Vector(v.tolist()) for v in frame)
    center = Vector(origin.tolist()) * 1000
    out = right.cross(Z)

    def panel(x, y, depth):
        return center + x*right + y*up - depth*normal

    def body(x, radius, z):
        return x*right + radius*out + z*Z

    # H-shaped cradle. Only the four elastomer pads project beyond depth 65.
    for side in SIDES:
        x = side*42
        m.plate(panel(x, 0, 68), (20, 102, 6), 'slate', 4, axis=normal, across=right)
        for h in (-38, 38):
            m.shaft(panel(x, h, 59.5), normal, 8.5, 11, 'rubber')
            m.screw(panel(x, h, 71), -normal, 3.5)
        # Rear feet sit behind the cooling fins. Side feet clear the swept wheels.
        radius = (164, 152, 205, 152)[index]
        m.plate(body(x, radius, 134), (30, 24, 13), 'black', 4, across=right)
        for delta in (-10, 10):
            m.screw(body(x+delta, radius, 140.5), Z)
        foot = body(x, radius, 140)
        knee = panel(x, -27, 76)
        shoulder = panel(x, 24, 76)
        m.rail(foot, knee, 14, 16, 'alloy')
        m.plate(panel(x, 0, 76), (13, 62, 11), 'black', 2, axis=normal, across=right)
        for joint in (knee, shoulder):
            m.shaft(joint, right, 7.5, 16, 'slate')
            m.screw(joint+side*8*right, side*right)
        if index % 2:
            # Outboard arms fold back into the same shoe between the wheels.
            brace = foot
        else:
            # Front and rear struts key into the two central uprights.
            brace = body(side*98, 3 if index == 0 else 32, 366)
        m.rail(brace, shoulder, 11, 13, 'slate')
        m.rail(brace+side*6*right, shoulder+side*6*right, 4, 7, 'team')

    m.plate(panel(0, 0, 69), (90, 24, 7), 'black', 3, axis=normal, across=right)
    m.plate(panel(0, 0, 76), (29, 19, 8), 'slate', 4, axis=normal, across=right)
    if index == 0:
        m.cable([(-36, 35, 184), (-30, -45, 170), (-32, -92, 295), panel(-6, 0, 80)], 4)
        m.cable([(-12, 35, 184), (-4, -43, 157), (-6, -90, 253), panel(6, 0, 80)], 2.3, 'copper')
    elif index == 2:
        m.shaft(body(0, 190, 185), out, 8, 10, 'rubber')
        m.cable([body(0, 195, 185), body(0, 245, 181),
                 body(0, 161, 258), panel(0, 0, 80)], 3.5)
    else:
        m.shaft(body(0, 156, 131), Z, 8, 8, 'rubber')
        m.cable([body(0, 156, 135), body(0, 151, 193),
                 body(0, 169, 218), panel(0, 0, 80)], 3.5)
    return m


def _gantry():
    m = _Part()
    # Paired slotted uprights and triangulated side rails carry the optical head.
    for s in SIDES:
        x = s*101
        m.plate((x, 15, 295), (28, 36, 312), 'alloy')
        m.plate((x, -3, 297), (6, 1.8, 294), 'black')
        m.plate((x-s*14, 15, 297), (1.8, 7, 294), 'black')
        m.plate((x, 15, 141), (42, 58, 27), 'slate', 7)
        m.plate((x, 15, 441), (39, 55, 20), 'slate', 6)
        for y in (-6, 36):
            m.screw((x+13*s, y, 154.5), Z)
        for y, height in [(-140, 322), (185, 392)]:
            m.plate((s*123, y, 135), (38, 44, 15), 'black', 7)
            for d in SIDES:
                m.screw((s*136, y+11*d, 142.5), Z)
            for off, thickness, mat in [(120, 10, 'slate'), (128, 6, 'team')]:
                m.rail((s*off, y, 141), (s*off, 15, height), thickness, 25, mat)
            for yy, z in [(y, 150), (15, height-6)]:
                m.shaft((s*123, yy, z), X, 11, 19, 'black')
                m.screw((s*132.5, yy, z), s*X, 4.5)
        m.plate((s*122, 15, 353), (12, 27, 108), 'black', 3)
        m.plate((s*101, -6, 366), (29, 8, 37), 'slate')
        for z in (355, 377):
            m.screw((x, -10, z), -Y, 4)
        # Short cheek fairings with dark air channels between the folded ribs.
        m.plate((s*121, 15, 402), (11, 87, 58), 'slate', 5)
        m.plate((s*127, 15, 403), (44, 70, 4), 'black', 9, axis=s*X)
        for i in range(-2, 3):
            m.rail((s*130, 11*i+6, 388), (s*130, 11*i+23, 416), 3, 4, 'alloy', 1)
        for y in (-20, 49):
            m.screw((s*126.5, y, 386), s*X)
    m.plate((0, 15, 361), (181, 20, 20), 'slate')
    m.plate((0, 15, 454), (256, 136, 8), 'slate', 23)
    m.plate((0, 15, 459), (248, 130, 3), 'team', 21)
    for side in SIDES:
        for y in (-19, 49):
            m.screw((108*side, y, 460.5), Z, 4)
    return m


def _instruments():
    m = _Part()
    # Short stereo baseline, recessed optics and shock-isolated scanner.
    m.plate((0, 10, 484), (194, 107, 48), 'black', 15, 2)
    m.plate((0, -44, 484), (172, 41, 5), 'slate', 8, axis=-Y)
    m.plate((0, -47, 484), (91, 24, 5), 'socket', 7, axis=-Y)
    for i in range(-6, 7):
        m.plate((i*6, -50, 484), (2, 2, 18), 'black', .6)
    for s in SIDES:
        p = Vector((s*63, -46, 484))
        m.turned(p, -Y, [(0, 17), (4, 17), (7, 15), (8, 14)], 'black', 32)
        m.shaft(p-8*Y, Y, 13, 1, 'steel', 28)
        m.shaft(p-9*Y, Y, 12, 2, 'socket', 28)
        m.turned(p, -Y, [(9.8, 9), (10.5, 8), (11, 6), (11.3, 3)], 'optic', 28)
        for z in (471, 497):
            m.screw((s*81, -46.5, z), -Y, 2.4)
        for i in range(5):
            m.plate((s*97, -14+i*13, 484), (4, 6, 37), 'slate')
        for y in (-16, 40):
            m.screw((s*77, y, 508), Z)
    center = Vector((0, 12, 508))
    m.turned(center, Z, [(0, 47), (3, 49), (8, 49), (9, 47)], 'rubber', 40)
    m.turned(center, Z, [(9, 48), (11, 51), (21, 51), (23, 47)], 'slate', 40)
    m.shaft(center + 34*Z, Z, 45, 24, 'optic', 48)
    m.turned(center, Z, [(46, 47), (48, 50), (56, 50), (61, 44)], 'black', 40)
    m.shaft(center + 52*Z, Z, 50.3, 3, 'team', 40)
    m.shaft(center + 61*Z, Z, 34, 2, 'slate', 36)
    return m


def _electronics():
    m = _Part()
    # Ribbed enclosure with plug collars and a service loop to the instrument.
    m.plate((0, 122, 134), (204, 148, 13), 'slate', 13)
    m.plate((0, 122, 186), (177, 129, 94), 'black', 11, 2)
    m.plate((0, 122, 234), (184, 135, 8), 'alloy', 12)
    for i in range(-8, 9):
        m.plate((8*i, 122, 246), (3, 116, 17), 'slate', 1.2)
    for s in SIDES:
        for y in (68, 176):
            m.screw((s*79, y, 238), Z)
        for z in (154, 165, 176, 187, 198, 209, 220):
            m.plate((s*89, 122, z), (4, 88, 5), 'slate')
        m.plate((s*75, 58, 186), (7, 5, 75), 'team')
    m.plate((0, 56, 184), (114, 12, 47), 'slate', 6)
    for x in (-36, -12, 12, 36):
        m.shaft((x, 46, 184), Y, 9, 10, 'steel', 10)
        m.shaft((x, 39, 184), Y, 7, 8, 'rubber')
    for x, end_x, mat in [(12, 29, 'cable'), (36, 52, 'copper')]:
        m.shaft((end_x, 15, 446), Z, 7, 9, 'rubber')
        m.cable([(x, 35, 184), (x+46, -74, 220), (end_x+4, -46, 413),
                 (end_x, 15, 443)], 3.1, mat)
    return m


def build_robot(blue: bool) -> bpy.types.Object:
    """Build a stationary, unlit chassis, returning its movable root in metres."""
    scene = bpy.context.scene
    palette = _materials(blue)
    root = bpy.data.objects.new('Competition rover ' + ('blue' if blue else 'red'), None)
    root.empty_display_size = .08
    scene.collection.objects.link(root)

    def attach(name, mesh):
        item = bpy.data.objects.new(name, mesh)
        scene.collection.objects.link(item)
        item.parent = root
        return item

    wheels = {s: _wheel(s).mesh('Rollers %d' % s, palette) for s in SIDES}
    for side in SIDES:
        for y in _WHEEL_Y:
            corner = ('F' if y < 0 else 'R') + ('L' if side < 0 else 'R')
            wheel = attach('Omni wheel ' + corner, wheels[side * (1 if y < 0 else -1)])
            wheel.location = (side*.220, y*.001, .082)
            wheel.rotation_euler.z = 0 if side > 0 else pi
            wheel['wheel_side'] = side
    for i, face in enumerate(('front', 'right', 'rear', 'left')):
        name = 'Panel mount ' + face
        attach(name, _carrier(i).mesh(name, palette))
    for name, part in [('Chassis', _chassis), ('Fenders', _fenders),
                       ('Truss', _gantry), ('Optical sensors', _instruments),
                       ('Electronics', _electronics)]:
        attach(name, part().mesh(name, palette))
    return root
