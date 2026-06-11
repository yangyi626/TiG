from __future__ import annotations


def rationale_template(action: str) -> str:
    if action == "Attack Enemy Tower":
        reason = "当前建筑相关状态变化明显，应优先利用推进机会攻击敌方防御塔，扩大地图控制与兵线压力。"
    elif action == "Attack Enemy Crystal":
        reason = "当前最高价值目标是敌方水晶，若具备推进条件，应优先终结比赛。"
    elif action == "Defend Own Tower":
        reason = "己方防御塔承压时，防守优先级较高，应先稳住建筑和兵线安全。"
    elif action == "Defend Own Crystal":
        reason = "己方水晶是最高优先级防守目标，一旦附近有威胁，应立即回防。"
    elif action == "Attack Enemy Hero":
        reason = "当前英雄相关状态变化明显，说明存在交战机会，应优先处理敌方英雄以创造人数或血量优势。"
    elif action == "Clear Minions":
        reason = "当前兵线状态变化明显，清理兵线能缓解防守压力，并为后续推塔或转线创造条件。"
    elif action == "Farm Jungle":
        reason = "当前野区或中立单位状态变化明显，在没有更高优先级事件时，刷野能提升经济和等级。"
    elif action == "Attack Tyrant":
        reason = "暴君等关键中立资源会影响团队节奏，若具备争夺条件，应围绕该资源行动。"
    elif action == "Group":
        reason = "当前单独行动收益不高，与队友集合可以提升团战和目标争夺的成功率。"
    elif action == "Recall":
        reason = "当前状态不适合继续推进或交战，回城可以恢复状态并重新组织下一轮节奏。"
    else:
        reason = "当前没有明确高优先级事件，应保持稳健，继续观察局势并避免无谓风险。"
    return f"<think>{reason}</think><answer>{action}</answer>"
