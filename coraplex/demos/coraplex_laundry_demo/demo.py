from dataclasses import dataclass
from enum import Enum

from coraplex.demonstrations import RobotDemonstration
from coraplex.plans.context_extensions import RobotAccess
from coraplex.plans.executors import PhysicallySimulatedPlanExecutor
from coraplex.robot_plans.actions.core.navigation import NavigateAction
from coraplex.robot_plans.actions.core.robot_body import MoveTorsoAction, ParkArmsAction
from cramph.context import StatechartContext, ContextExtension
from cramph.statechart import Statechart
from cramph.composites import Sequence
from semantic_digital_twin.collision_checking.collision_rules import AllowCollisionBetweenGroups
from semantic_digital_twin.datastructures.definitions import TorsoState
from semantic_digital_twin.predefined_maps.kitchen_environment import KitchenEnvironment
from semantic_digital_twin.robots.hsrb import HSRB
from semantic_digital_twin.semantic_annotations.semantic_annotations import WashingMachine, Floor
from semantic_digital_twin.specifications.robots import RobotSpecification
from semantic_digital_twin.specifications.worlds import WorldSpecification
from semantic_digital_twin.world import World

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
        [washing_machine] = world.get_semantic_annotations_by_type(WashingMachine)
        [door] = washing_machine.doors
        door.root.parent_connection.position = 1.570796

    def is_scene_populated(self, world: World) -> bool:
        return bool(world.get_semantic_annotations_by_type(WashingMachine))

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
        return [RobotAccess(robot=robot)]

    def build_statechart(self, context: StatechartContext) -> Statechart:
        robot = context.require_extension(extension_type=RobotAccess).robot
        [washing_machine] = context.world.get_semantic_annotations_by_type(WashingMachine)

        statechart = Statechart(context=context)
        statechart.add_node(
            node=Sequence(
                nodes=[
                    ParkArmsAction(arms=robot.all_arms),
                    MoveTorsoAction(torso_state=TorsoState.HIGH),
                    MoveTorsoAction(torso_state=TorsoState.LOW),
                    NavigateAction(planar_goal_pose=washing_machine.root.global_pose)
                ]
            )
        )

        return statechart

def main() -> World:
    print("Hello, world!")
    return Demo(
        used_robot=HSRB,
        ros_node_name="hsr_laundry_demo",
        executor_type=PhysicallySimulatedPlanExecutor,
        collision_avoidance=True,
    ).run()

if __name__ == "__main__":
    main()
