"""Chess robot: a Franka arm moves chess pieces from typed commands, inside Isaac Sim 6.2.

Built on NVIDIA's official pick-and-place example (RMPflow controller), like the factory project.

Start:  drag your scene file (e.g. chess_room.usd) onto run_chess_robot.bat
Then type in the "Chess robot" window:
    move e2 e4            move a piece from e2 to e4
    e2 e4                 same, short form
    move e2 forward 2     forward = towards the other side for that piece's colour
    move e4 backward 1
    move b1 left 1 / right 1
If the target square has a piece, that piece is captured first (put on the board's side border).
"Run commands.txt" runs every line of commands.txt in this folder, one after another.
Press Stop then Play in Isaac Sim to reset all pieces to the start.
"""

from __future__ import annotations

import argparse
import math
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("--scene", default=str(HERE.parent / "chess_scene_robot.usda"), help="Scene .usd (Z-up, metres)")
parser.add_argument("--commands", default=str(HERE / "commands.txt"))
args, _ = parser.parse_known_args()

# chess_board_and_pieces.usd layout (board's own frame, metres): squares 6 cm, white on +Y side, a-file on +X
SQ = 0.06
FILES = "abcdefgh"
GRAVE_X = 0.272          # side border just outside the a-file (+X) and h-file (-X)
DT = 1.0 / 60.0

from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": False})

import omni.kit.app

omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate("isaacsim.robot_motion.examples", True)

import isaacsim.core.experimental.utils.app as app_utils
import isaacsim.core.experimental.utils.stage as stage_utils
import isaacsim.robot_motion.experimental.motion_generation as mg
import numpy as np
import omni.ui as ui
import warp as wp
from isaacsim.core.experimental.prims import RigidPrim
from isaacsim.core.simulation_manager import SimulationManager
from isaacsim.robot_motion.cumotion import RmpFlowController, load_cumotion_supported_robot
from isaacsim.robot_motion.examples.manipulation import (
    GripperCommand,
    JointGripperConfig,
    JointGripperController,
    ManipulationScenario,
    PickPlaceController,
    PickPlacePhase,
)
from pxr import Gf, Usd, UsdGeom, UsdPhysics

ROBOT = "/World/chess_robot"


def log(msg: str) -> None:
    print(msg, flush=True)
    status.append(msg)
    if status_label is not None:
        status_label.text = "\n".join(status[-7:])


status: list[str] = []
status_label = None


# ------------------------------------------------------------------ scene
log(f"[scene] opening {args.scene}")
ok, _ = stage_utils.open_stage(args.scene)
if not ok:
    raise RuntimeError(f"Could not open {args.scene}")
while stage_utils.is_stage_loading():
    simulation_app.update()
stage = stage_utils.get_current_stage()
xc = UsdGeom.XformCache(Usd.TimeCode.Default())
bbc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])

pieces_prim = next((p for p in stage.Traverse() if p.GetName() == "Pieces"
                    and any(c.GetName().startswith(("white_", "black_")) for c in p.GetChildren())), None)
if pieces_prim is None:
    raise RuntimeError("Could not find the chess pieces. Is chess_board_and_pieces.usd in your scene?")
board_root = pieces_prim.GetParent()
board_mat = xc.GetLocalToWorldTransform(board_root)
log(f"[board] found at {board_root.GetPath()}")


def local_to_world(x: float, y: float, z: float = 0.0) -> np.ndarray:
    return np.array(board_mat.Transform(Gf.Vec3d(x, y, z)), dtype=float)


def square_xy_local(sq: str) -> tuple[float, float]:
    f, r = FILES.index(sq[0]), int(sq[1])
    return (3.5 - f) * SQ, (3.5 - (r - 1)) * SQ


light = stage.GetPrimAtPath(str(board_root.GetPath()) + "/ChessBoard/board_light_squares")
board_top = bbc.ComputeWorldBound(light if light.IsValid() else board_root).ComputeAlignedRange().GetMax()[2]

# pieces: name like white_pawn_e2 -> starting square
start_board: dict[str, str] = {}
heights: dict[str, float] = {}
for p in pieces_prim.GetChildren():
    m = re.match(r"(white|black)_(\w+)_([a-h][1-8])$", p.GetName())
    if not m:
        continue
    start_board[m.group(3)] = str(p.GetPath())
    rng = bbc.ComputeWorldBound(p).ComputeAlignedRange()
    heights[str(p.GetPath())] = rng.GetMax()[2] - rng.GetMin()[2]
log(f"[board] {len(start_board)} pieces, board top at z={board_top:.3f}")

# robot spot: on the table, 45 cm behind the white side, so every square is in reach.
# (Any Franka already in the scene is switched off and replaced by NVIDIA's standard one.)
for p in list(stage.Traverse()):
    if p.HasAPI(UsdPhysics.ArticulationRootAPI) and "franka" in str(p.GetPath()).lower():
        top = p
        while str(top.GetParent().GetPath()) not in ("/", "/World"):
            top = top.GetParent()
        top.SetActive(False)
        log(f"[robot] switched off {top.GetPath()}; using NVIDIA's standard Franka instead")
        break
base = local_to_world(0.0, 0.55, 0.0)
log(f"[robot] base at {np.round(base, 3)} (55 cm behind the board centre)")
for gp in [p for p in stage.Traverse() if p.GetName().lower().startswith("groundplane")]:
    z = xc.GetLocalToWorldTransform(gp).ExtractTranslation()[2]
    if abs(z) > 0.5:
        gp.SetActive(False)
        log(f"[scene] switched off a floating {gp.GetName()} at z={z:.1f} m")

SimulationManager.setup_simulation(dt=DT, device="cpu")
scenario = ManipulationScenario("franka", robot_prim_path=ROBOT, offset=tuple(float(v) for v in base))
scenario.setup_scene()

# the planner only needs the pieces; room, table and board are ignored
pieces_path = str(pieces_prim.GetPath())
ignore: list[str] = []


def collect(prim: Usd.Prim) -> None:
    for c in prim.GetChildren():
        path = str(c.GetPath())
        if path == pieces_path or path == ROBOT:
            continue
        if pieces_path.startswith(path + "/"):
            collect(c)
        else:
            ignore.append(path)


collect(stage.GetPseudoRoot())


# ------------------------------------------------------------------ controller (as in NVIDIA's example)
def make_controller() -> PickPlaceController:
    cumotion_robot = load_cumotion_supported_robot(scenario.robot_config.name)
    tool = scenario.robot_config.tool.controller_frame
    arm = RmpFlowController(cumotion_robot=cumotion_robot, cumotion_world_interface=scenario.world_interface,
                            robot_joint_space=scenario.joint_space, robot_site_space=scenario.site_space, tool_frame=tool)
    g = scenario.robot_config.gripper
    assert isinstance(g, JointGripperConfig)
    open_pos = [min(float(v), 0.03) for v in list(g.open_positions)]   # open 6 cm, fits between pieces
    common = dict(robot_joint_space=scenario.joint_space, joint_names=g.joint_names, open_positions=open_pos,
                  closed_positions=g.closed_positions, position_tolerance=g.position_tolerance,
                  velocity_tolerance=g.velocity_tolerance, minimum_close_fraction=g.minimum_close_fraction)
    return PickPlaceController(
        arm_controller=arm,
        gripper_open_controller=JointGripperController(**common, command=GripperCommand.OPEN),
        gripper_close_controller=JointGripperController(**common, command=GripperCommand.CLOSE),
        robot_site_space=scenario.site_space, tool_frame=tool,
        controller_to_grasp_position=scenario.robot_config.tool.controller_to_grasp_position,
        controller_to_grasp_orientation=scenario.robot_config.tool.controller_to_grasp_orientation,
        grasp_orientation=scenario.robot_config.grasp_orientation,
        approach_height=0.18,
        phase_timeouts={PickPlacePhase.APPROACH_PICK: 12.0, PickPlacePhase.APPROACH_PLACE: 12.0,
                        PickPlacePhase.DESCEND_PICK: 10.0},
    )


def make_goal(pick, place) -> mg.RobotState:
    names = [PickPlaceController.PICK_SITE, PickPlaceController.PLACE_SITE]
    return mg.RobotState(sites=mg.SpatialState.from_name(
        spatial_space=names, positions=(names, wp.array([pick, place], dtype=wp.float32, device="cpu"))))


class Game:
    """Board state + robot, rebuilt after every Stop/Play."""

    def __init__(self) -> None:
        self.ready = False

    def start(self) -> None:
        scenario.refresh_robot_prims()
        scenario.initialize_world_binding(exclude_prim_paths=ignore)
        self.controller = make_controller()
        self.board = dict(start_board)              # square -> piece path
        self.rigid = {p: RigidPrim(p) for p in start_board.values()}
        # pieces stand 6 cm apart: if the planner avoids them the hand can never get down to one
        scenario.set_planning_obstacles_enabled(tuple(start_board.values()), False)
        self.grave = {"white": 0, "black": 0}
        for _ in range(30):
            simulation_app.update()
        self.ready = True
        log("Ready. Type a move like  move e2 e4  and press Move.")

    # one pick-and-place with the robot
    def pick_place(self, path: str, target: np.ndarray) -> bool:
        grip = min(0.45 * heights[path], 0.045)          # hold the piece below its middle
        now = self.rigid[path].get_world_poses()[0].numpy()[0]
        pick = (float(now[0]), float(now[1]), float(now[2] + grip))
        place = (float(target[0]), float(target[1]), float(board_top + grip + 0.003))
        goal = make_goal(pick, place)
        c, t, off = self.controller, 0.0, False
        if not c.reset(scenario.read_robot_state(), goal, t=t):
            log(f"   could not start: {c.failure_reason}")
            return False
        try:
            while simulation_app.is_running() and not c.is_done and not c.failed:
                simulation_app.update()
                if app_utils.is_stopped():
                    return False
                if app_utils.is_playing() and SimulationManager.is_simulating():
                    t += DT
                    scenario.sync_world()
                    desired = c.forward(scenario.read_robot_state(), goal, t)
                    if desired is None:
                        break
                    scenario.apply_robot_state(desired)
        finally:
            pass
        for _ in range(40):
            simulation_app.update()
        p = self.rigid[path].get_world_poses()[0].numpy()[0]
        err = math.hypot(p[0] - target[0], p[1] - target[1])
        if c.failed or not c.is_done:
            log(f"   failed: {c.failure_reason}")
            return False
        if err > 0.025:
            log(f"   placed {err * 100:.1f} cm away from the target")
            return False
        return True

    def move(self, src: str, dst: str) -> None:
        if src not in self.board:
            log(f"No piece on {src}.")
            return
        piece = self.board[src]
        name = piece.split("/")[-1]
        if dst in self.board:                           # capture: put the other piece on the side border
            victim = self.board[dst]
            vcol = victim.split("/")[-1].split("_")[0]
            k = self.grave[vcol]
            self.grave[vcol] += 1
            gx = GRAVE_X if vcol == "white" else -GRAVE_X
            gy = (3.5 - (k % 8)) * SQ * (1 if vcol == "white" else -1)
            log(f"Capture: taking {victim.split('/')[-1]} off {dst}")
            if not self.pick_place(victim, local_to_world(gx, gy)):
                return
            del self.board[dst]
        log(f"Moving {name}: {src} -> {dst}")
        if self.pick_place(piece, local_to_world(*square_xy_local(dst))):
            del self.board[src]
            self.board[dst] = piece
            log(f"   done: {src} -> {dst}")

    def command(self, text: str) -> None:
        t = re.sub(r"[,;]", " ", text).strip().lower()
        if not t or t.startswith("#"):
            return
        m = re.match(r"^(?:move\s+)?([a-h][1-8])\s*(?:-|to|\s)\s*([a-h][1-8])$", t)
        if m:
            return self.move(m.group(1), m.group(2))
        m = re.match(r"^(?:move\s+)?([a-h][1-8])\s+(forward|backward|left|right)\s*(\d)?$", t)
        if m:
            src, way, n = m.group(1), m.group(2), int(m.group(3) or 1)
            if src not in self.board:
                return log(f"No piece on {src}.")
            white = self.board[src].split("/")[-1].startswith("white")
            f, r = FILES.index(src[0]), int(src[1])
            step = n if white else -n
            if way == "forward": r += step
            elif way == "backward": r -= step
            elif way == "left": f -= step     # left as seen by that piece's player
            else: f += step
            if not (0 <= f < 8 and 1 <= r <= 8):
                return log(f"{text}: that goes off the board.")
            return self.move(src, f"{FILES[f]}{r}")
        log(f"Didn't understand '{text}'. Try:  move e2 e4   or   move e2 forward 2")


game = Game()
queue: list[str] = []


def run_file() -> None:
    try:
        lines = Path(args.commands).read_text(encoding="utf-8").splitlines()
    except OSError:
        return log(f"No commands.txt found at {args.commands}")
    queue.extend(l for l in lines if l.strip() and not l.strip().startswith("#"))
    log(f"Queued {len(queue)} moves from commands.txt")


# ------------------------------------------------------------------ the command window
window = ui.Window("Chess robot", width=460, height=330)
with window.frame:
    with ui.VStack(spacing=6, height=0):
        ui.Label("Type a move, for example:  move e2 e4   |   move e2 forward 2", height=20)
        text_model = ui.SimpleStringModel("move e2 e4")
        ui.StringField(text_model, height=30)
        with ui.HStack(height=32, spacing=6):
            ui.Button("Move", clicked_fn=lambda: queue.append(text_model.get_value_as_string()))
            ui.Button("Run commands.txt", clicked_fn=run_file)
        ui.Label("Stop then Play in Isaac Sim puts every piece back to the start.", height=20)
        status_label = ui.Label("Starting...", word_wrap=True, height=150)

app_utils.play()
for _ in range(30):
    simulation_app.update()
while simulation_app.is_running():
    simulation_app.update()
    if app_utils.is_stopped():
        game.ready = False
        queue.clear()
        continue
    if app_utils.is_playing() and not game.ready:
        game.start()
    if game.ready and queue:
        game.command(queue.pop(0))
simulation_app.close()
