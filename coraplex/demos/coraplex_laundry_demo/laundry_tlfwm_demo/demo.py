import math
from dataclasses import dataclass
from enum import Enum

import mujoco
import numpy as np

from coraplex.demonstrations import RobotDemonstration
from coraplex.locations.locations import ReachabilityLocation
from coraplex.plans.context_extensions import RobotAccess
from coraplex.plans.executors import PhysicallySimulatedPlanExecutor
from coraplex.querying.grasp_closeness import GraspsByCloseness
from coraplex.robot_plans.actions.core.misc import MoveToReach
from coraplex.robot_plans.actions.core.navigation import NavigateAction, PathPlanningNavigateAction, \
    GetReadyToDriveAction
from coraplex.robot_plans.actions.core.pick_up import PickUpAction, ReachAction, \
    VerticalPickUpFromHorizontalContainerAction
from coraplex.robot_plans.actions.core.robot_body import MoveTorsoAction, ParkArmsAction, MoveManipulatorAction, \
    SetGripperAction, FollowToolCenterPointPathAction
from cramph.context import StatechartContext, ContextExtension
from cramph.executor import StatechartExecutor, SimulationPacer
from cramph.statechart import Statechart
from cramph.composites import Sequence, Parallel
from giskardpy.motion_control import MotionControl
from giskardpy.motion_statechart.tasks.cartesian_tasks import CartesianPosition, CartesianPose
from giskardpy.motion_statechart.tasks.joint_tasks import JointPositionList
from giskardpy.qp.qp_controller_config import QPControllerConfig
from krrood_spatial_math.spatial_types import Pose, Pose2D, HomogeneousTransformationMatrix, RotationMatrix
from probabilistic_model.bayesian_network.bayesian_network import Root
from semantic_digital_twin import world
from semantic_digital_twin.adapters.multi_sim import MujocoSim
from semantic_digital_twin.collision_checking import collision_rules
from semantic_digital_twin.collision_checking.collision_rules import AllowCollisionBetweenGroups
from semantic_digital_twin.datastructures.definitions import TorsoState, GripperState
from semantic_digital_twin.datastructures.joint_state import JointState
from semantic_digital_twin.grasping.grasp_candidates import GraspCandidate
from semantic_digital_twin.predefined_maps.kitchen_environment import KitchenEnvironment
from semantic_digital_twin.robots.hsrb import HSRB, HSRBJoint, HSRBGripper
from semantic_digital_twin.robots.robot_parts import AbstractRobotPart
from semantic_digital_twin.semantic_annotations.mixins import HasRootKinematicStructureEntity, HasRootBody
from semantic_digital_twin.semantic_annotations.semantic_annotations import WashingMachine, Floor, LaundryBasket, TShirt
from semantic_digital_twin.specifications.connections import Connection6DoFSpecification
from semantic_digital_twin.specifications.robots import RobotSpecification
from semantic_digital_twin.specifications.worlds import WorldSpecification
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.geometry import Scale
from semantic_digital_twin.world_description.kinematic_chain import KinematicChain


class SceneEntity(Enum):
    FLOOR = "floor"
    TABLE = "table"
    T_SHIRT = "t_shirt"
    WASHING_MACHINE = "washing_machine"
    LAUNDRY_BASKET = "laundry_basket"

@dataclass
class Demo(RobotDemonstration):
    def scene_specification(self) -> WorldSpecification:
        return WorldSpecification(world_source=KitchenEnvironment())

    def robot_specification(self) -> RobotSpecification:
        return RobotSpecification(self.used_robot)

    def populate_scene(self, world: World) -> None:
        # Washing Machine with an open door
        [washing_machine] = world.get_semantic_annotations_by_type(WashingMachine)
        [door] = washing_machine.doors
        [drum] = washing_machine.containers
        door.root.parent_connection.position = 1.9#(2*math.pi)/3

        # Empty laundry basket
        with world.modify_world():
            basket = LaundryBasket.create_with_new_body_in_world(
                name=SceneEntity.LAUNDRY_BASKET.value,
                world=world,
                world_root_T_self=HomogeneousTransformationMatrix.from_xyz_rpy(x=washing_machine.root.global_pose.x, y=washing_machine.root.global_pose.y)
                                  @ HomogeneousTransformationMatrix.from_xyz_rpy(x=1, y=0.6, z=0.01, yaw=math.pi),
                parent_connection_specification=Connection6DoFSpecification(),
                scale=Scale(0.35, 0.5, 0.25),
            )

            tshirt1 = TShirt.create_with_new_body_in_world(
                name=SceneEntity.T_SHIRT.value + "1",
                world=world,
                world_root_T_self=HomogeneousTransformationMatrix.from_xyz_rpy(x=drum.root.global_pose.x, y=drum.root.global_pose.y, z=drum.root.global_pose.z),
                parent_connection_specification=Connection6DoFSpecification(),
                scale=Scale(x=0.1, y=0.1, z=0.05)
            )

            tshirt2 = TShirt.create_with_new_body_in_world(
                name=SceneEntity.T_SHIRT.value + "2",
                world=world,
                world_root_T_self=HomogeneousTransformationMatrix.from_xyz_rpy(x=drum.root.global_pose.x + 0.02, y=drum.root.global_pose.y-0.15, z=drum.root.global_pose.z+0.05),
                parent_connection_specification=Connection6DoFSpecification(),
                scale=Scale(x=0.1, y=0.1, z=0.05)
            )

            tshirt3 = TShirt.create_with_new_body_in_world(
                name=SceneEntity.T_SHIRT.value + "3",
                world=world,
                world_root_T_self=HomogeneousTransformationMatrix.from_xyz_rpy(x=drum.root.global_pose.x + 0.03, y=drum.root.global_pose.y+0.15, z=drum.root.global_pose.z-0.05),
                parent_connection_specification=Connection6DoFSpecification(),
                scale=Scale(x=0.1, y=0.1, z=0.05)
            )

    def is_scene_populated(self, world: World) -> bool:
        return bool(world.get_semantic_annotations_by_type(WashingMachine)) and bool(world.get_semantic_annotations_by_type(LaundryBasket)) and bool(world.get_semantic_annotations_by_type(TShirt))

    def build_context_extensions(self, world: World) -> list[ContextExtension]:
        [robot] = world.get_semantic_annotations_by_type(self.used_robot)

        # With this the simulation won't break, due to the Robot being too close to the floor.
        with world.modify_world():
            world.collision_manager.add_ignore_collision_rule(
                AllowCollisionBetweenGroups(
                    body_group_a=robot.bodies_with_collision,
                    body_group_b=[
                        floor.root
                        for floor in world.get_semantic_annotations_by_type(Floor)
                    ],
                )
            )
            world.collision_manager.add_ignore_collision_rule(
                AllowCollisionBetweenGroups(
                    body_group_a=robot.bodies_with_collision,
                    body_group_b=[
                        tshirt.root
                        for tshirt in world.get_semantic_annotations_by_type(TShirt)
                    ],
                )
            )
        return [RobotAccess(robot=robot)]

    def build_simulation(self, world: World) -> MujocoSim:
        return MujocoSim(
            world=world,
            headless=False,
            cone=mujoco.mjtCone.mjCONE_ELLIPTIC,
            noslip_iterations=3,
        )

    def build_statechart(self, context: StatechartContext) -> Statechart:
        robot = context.require_extension(extension_type=RobotAccess).robot
        [arm] = robot.all_arms

        [washing_machine] = context.world.get_semantic_annotations_by_type(WashingMachine)
        [drum] = washing_machine.containers


        robot_infront_wm = Pose2D.from_xy_yaw(x=washing_machine.root.global_pose.x + 1.5, y=washing_machine.root.global_pose.y + 0, yaw=math.pi, reference_frame=context.world.root)

        statechart = Statechart(context=context)
        statechart.add_node(node=
            Sequence(
                nodes=[
                    PathPlanningNavigateAction(planar_goal_pose=robot_infront_wm),
                    Parallel(
                        nodes=[
                            JointPositionList(goal_state=JointState.from_mapping(
                                {context.world.get_connection_by_name(HSRBJoint.TORSO_LIFT): 0.10})),
                            JointPositionList(goal_state=JointState.from_mapping(
                                {context.world.get_connection_by_name(HSRBJoint.ARM_FLEX): -math.pi / 2})),
                        ]
                    ),
                    NavigateAction(planar_goal_pose=Pose2D.from_xy_yaw(x=drum.root.global_pose.x + 0.7,
                                                                       y=drum.root.global_pose.y,
                                                                       reference_frame=context.world.root)),
                    Parallel(
                        nodes=[
                            JointPositionList(goal_state=JointState.from_mapping(
                                {context.world.get_connection_by_name(HSRBJoint.WRIST_FLEX): -math.pi / 4})),
                            JointPositionList(goal_state=JointState.from_mapping(
                                {context.world.get_connection_by_name(HSRBJoint.WRIST_ROLL): -math.pi / 2})),
                        ]
                    ),
                    #VerticalPickUpFromHorizontalContainerAction(arm=arm, grasp_candidate=GraspCandidate(graspable=tshirt1.bodies, ))
                ]
            )
        )

        return statechart


def main() -> World:
    return Demo(
        used_robot=HSRB,
        ros_node_name="hsr_laundry_demo",
        executor_type=PhysicallySimulatedPlanExecutor,
        collision_avoidance=True,
    ).run()

if __name__ == "__main__":
    main()