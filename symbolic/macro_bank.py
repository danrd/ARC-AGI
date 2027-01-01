"""Gradient-free, human-readable experience bank of verified compositions.

Stores abstractions that have already passed strict generalization checks on
previous tasks (without ever storing dataset answers or training neural weights):

1. `grid_macros`: verified multi-step whole-grid transform compositions such as
   `"crop_content->rot90"` or `"panel_xor->flip_columns"` (`LOO == 1.0`).
2. `program_macros`: colour-abstracted multi-step RL action templates
   `[(family, level, first, second), ...]` promoted only from programs that
   passed `is_general_program` (`brittle == 0` / low MDL).

Cold start (`MacroBank()`) is empty so every task remains completely
independent of any dataset; populated banks only accelerate search priority.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple


@dataclass
class GridMacro:
    """One verified composite whole-grid transform (e.g. `'crop_content->rot90'`)."""
    name: str
    hits: int = 1
    mean_cost: float = 0.0


@dataclass
class ProgramMacro:
    """One colour-abstracted multi-step action template."""
    steps: Tuple[Tuple[str, str, str, Optional[str]], ...]  # (family, str(level), first, second)
    hits: int = 1
    mean_mdl: float = 0.0

    @property
    def key(self) -> str:
        return " -> ".join(
            f"{fam}({lv},{first}" + (f",{second})" if second is not None else ")")
            for fam, lv, first, second in self.steps
        )


def abstract_reactive_action(action: str) -> str:
    """Strip colour digits from direct Stage-2 reactive actions (`recolor_5` -> `recolor`)."""
    for prefix in ("recolor_", "fillholes_", "contour_"):
        if action.startswith(prefix) and action[len(prefix):].isdigit():
            return prefix[:-1]
    return action


def abstract_reactive_predicate(pred: str) -> str:
    """Strip colour digits from Stage-2 predicates (`col==5` -> `col==`)."""
    for prefix in ("col==", "touch_col==", "near_col=="):
        if pred.startswith(prefix):
            return prefix
    return pred


@dataclass
class ReactiveMacro:
    """One verified colour-abstracted Stage-2 reactive policy schema."""
    actions: Tuple[str, ...]
    predicates: Tuple[str, ...]
    hits: int = 1
    mean_mdl: float = 0.0

    @property
    def key(self) -> str:
        return f"actions={','.join(self.actions)}|preds={','.join(self.predicates)}"


@dataclass
class MacroBank:
    """Serializable, gradient-free library of verified cross-task compositions."""
    grid_macros: Dict[str, GridMacro] = field(default_factory=dict)
    program_macros: Dict[str, ProgramMacro] = field(default_factory=dict)
    reactive_macros: Dict[str, ReactiveMacro] = field(default_factory=dict)

    def record_grid_macro(self, transform_name: str, cost: float, loo_rate: float = 1.0) -> bool:
        """Promote a verified composite whole-grid transform (`"a->b"`) into the bank."""
        if "->" not in transform_name or loo_rate < 1.0 - 1e-9:
            return False
        prev = self.grid_macros.get(transform_name)
        if prev is None:
            self.grid_macros[transform_name] = GridMacro(transform_name, hits=1, mean_cost=round(cost, 4))
        else:
            n = prev.hits + 1
            prev.mean_cost = round((prev.mean_cost * prev.hits + cost) / n, 4)
            prev.hits = n
        return True

    def record_program_macro(
        self,
        steps: Sequence[Tuple[str, object, str, Optional[str]]],
        mdl: float,
        general_ok: bool = True,
    ) -> bool:
        """Promote a colour-abstracted multi-step program template (`len >= 2`) if verified general."""
        if not general_ok or len(steps) < 2:
            return False
        norm = tuple((str(fam), str(lv), str(first), None if second is None else str(second))
                     for fam, lv, first, second in steps)
        macro = ProgramMacro(steps=norm, hits=1, mean_mdl=round(mdl, 4))
        key = macro.key
        prev = self.program_macros.get(key)
        if prev is None:
            self.program_macros[key] = macro
        else:
            n = prev.hits + 1
            prev.mean_mdl = round((prev.mean_mdl * prev.hits + mdl) / n, 4)
            prev.hits = n
        return True

    def top_grid_macros(self, limit: int = 16) -> List[str]:
        """Most frequently verified composite transforms, highest hit count first."""
        ranked = sorted(self.grid_macros.values(), key=lambda m: (-m.hits, m.mean_cost, m.name))
        return [m.name for m in ranked[:limit]]

    def top_program_macros(self, limit: int = 12) -> List[ProgramMacro]:
        """Most frequently verified colour-abstracted multi-step templates, highest hit count first."""
        ranked = sorted(self.program_macros.values(), key=lambda m: (-m.hits, m.mean_mdl, m.key))
        return ranked[:limit]

    def family_boosts(self, strength: float = 0.35) -> Dict[str, float]:
        """Multiplicative search-priority boosts (`>= 1.0`) per action family from verified templates."""
        counts: Dict[str, int] = {}
        for macro in self.program_macros.values():
            for fam, _, _, _ in macro.steps:
                counts[fam] = counts.get(fam, 0) + macro.hits
        return {fam: 1.0 + strength * math.log1p(cnt) for fam, cnt in counts.items()}

    def record_reactive_macro(
        self,
        actions: Sequence[str],
        predicates: Sequence[str],
        mdl: float,
        loo_rate: float = 1.0,
    ) -> bool:
        """Promote a verified colour-abstracted Stage-2 reactive schema (`loo_rate >= 0.75`)."""
        if loo_rate < 0.75 - 1e-9 or not actions:
            return False
        abs_acts = tuple(dict.fromkeys(abstract_reactive_action(a) for a in actions))
        abs_preds = tuple(sorted({abstract_reactive_predicate(p) for p in predicates}))
        macro = ReactiveMacro(actions=abs_acts, predicates=abs_preds, hits=1, mean_mdl=round(mdl, 4))
        prev = self.reactive_macros.get(macro.key)
        if prev is None:
            self.reactive_macros[macro.key] = macro
        else:
            n = prev.hits + 1
            prev.mean_mdl = round((prev.mean_mdl * prev.hits + mdl) / n, 4)
            prev.hits = n
        return True

    def reactive_action_boosts(self, strength: float = 0.25) -> Dict[str, float]:
        """Priority boosts per abstracted Stage-2 reactive action family."""
        counts: Dict[str, int] = {}
        for macro in self.reactive_macros.values():
            for fam in macro.actions:
                counts[fam] = counts.get(fam, 0) + macro.hits
        return {fam: 1.0 + strength * math.log1p(cnt) for fam, cnt in counts.items()}

    def reactive_predicate_discounts(self, max_discount: float = 0.12) -> Dict[str, float]:
        """Gentle MDL cost discounts for structural Stage-2 predicates verified on prior tasks."""
        counts: Dict[str, int] = {}
        for macro in self.reactive_macros.values():
            for pred in macro.predicates:
                if pred.endswith("=="):
                    continue  # never bias colour-specific predicates across tasks
                counts[pred] = counts.get(pred, 0) + macro.hits
        return {pred: min(max_discount, 0.05 * math.log1p(cnt)) for pred, cnt in counts.items()}

    def to_dict(self) -> Dict[str, object]:
        return {
            "grid_macros": [
                {"name": m.name, "hits": m.hits, "mean_cost": m.mean_cost}
                for m in sorted(self.grid_macros.values(), key=lambda x: (-x.hits, x.name))
            ],
            "program_macros": [
                {"steps": [list(s) for s in m.steps], "hits": m.hits, "mean_mdl": m.mean_mdl}
                for m in sorted(self.program_macros.values(), key=lambda x: (-x.hits, x.key))
            ],
            "reactive_macros": [
                {"actions": list(m.actions), "predicates": list(m.predicates), "hits": m.hits, "mean_mdl": m.mean_mdl}
                for m in sorted(self.reactive_macros.values(), key=lambda x: (-x.hits, x.key))
            ],
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, object]) -> "MacroBank":
        bank = cls()
        for row in payload.get("grid_macros", ()) or ():
            gm = GridMacro(name=str(row["name"]), hits=int(row.get("hits", 1)),
                           mean_cost=float(row.get("mean_cost", 0.0)))
            bank.grid_macros[gm.name] = gm
        for row in payload.get("program_macros", ()) or ():
            steps = tuple((str(s[0]), str(s[1]), str(s[2]), None if s[3] is None else str(s[3]))
                          for s in row["steps"])
            pm = ProgramMacro(steps=steps, hits=int(row.get("hits", 1)),
                              mean_mdl=float(row.get("mean_mdl", 0.0)))
            bank.program_macros[pm.key] = pm
        for row in payload.get("reactive_macros", ()) or ():
            rm = ReactiveMacro(
                actions=tuple(str(a) for a in row.get("actions", ())),
                predicates=tuple(str(p) for p in row.get("predicates", ())),
                hits=int(row.get("hits", 1)),
                mean_mdl=float(row.get("mean_mdl", 0.0)),
            )
            bank.reactive_macros[rm.key] = rm
        return bank

    def save(self, path: Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=1) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "MacroBank":
        p = Path(path)
        if not p.exists():
            return cls()
        return cls.from_dict(json.loads(p.read_text(encoding="utf-8")))
