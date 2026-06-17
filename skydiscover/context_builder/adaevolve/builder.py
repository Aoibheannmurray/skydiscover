"""
AdaEvolve context builder for SkyDiscover.

Extends DefaultContextBuilder with AdaEvolve-specific prompt sections:
- Evaluator feedback from parent artifacts
- Paradigm breakthrough guidance
- Sibling context (previous mutations of the same parent)
- Error retry context

These are assembled into a ``search_guidance`` string and injected into
AdaEvolve-specific templates via the ``{search_guidance}`` placeholder.
"""

import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from skydiscover.config import Config
from skydiscover.context_builder.default import DefaultContextBuilder
from skydiscover.context_builder.utils import TemplateManager
from skydiscover.search.base_database import Program
from skydiscover.utils.metrics import get_score

logger = logging.getLogger(__name__)


class AdaEvolveContextBuilder(DefaultContextBuilder):
    """
    Context builder for AdaEvolve's adaptive evolutionary search.

    Adds a ``{search_guidance}`` section to the prompt containing:
    - Evaluator diagnostic feedback (from parent's artifacts)
    - Paradigm breakthrough guidance (when search is globally stagnating)
    - Sibling context (previous mutations of the same parent)
    - Error retry context (when retrying after a failed generation)

    The controller passes raw data via the ``context`` dict:
    - ``context["paradigm"]``: paradigm dict or None
    - ``context["siblings"]``: list of Program objects
    - ``context["error_context"]``: error string or None

    Evaluator feedback is extracted from the parent program's artifacts.
    """

    def __init__(self, config: Config):
        super().__init__(config)
        default_templates = str(Path(__file__).parent.parent / "default" / "templates")
        adaevolve_templates = str(Path(__file__).parent / "templates")
        self.template_manager = TemplateManager(
            default_templates, adaevolve_templates, self.context_config.template_dir
        )

    def build_prompt(
        self,
        current_program: Union[Program, Dict[str, Program]],
        context: Dict[str, Any] = None,
        **kwargs: Any,
    ) -> Dict[str, str]:
        """
        Build prompt with AdaEvolve-specific search guidance.

        Computes the ``search_guidance`` string from AdaEvolve context keys,
        then delegates to the parent's ``build_prompt`` which fills the
        ``{search_guidance}`` placeholder in AdaEvolve templates.
        """
        context = context or {}

        # Build the search guidance from AdaEvolve-specific context
        search_guidance = self._build_search_guidance(current_program, context)

        # Override any caller-supplied search_guidance with our computed one
        kwargs.pop("search_guidance", None)

        # Pass search_guidance through **kwargs to template.format()
        result = super().build_prompt(
            current_program,
            context,
            search_guidance=search_guidance,
            **kwargs,
        )

        # Collapse 3+ consecutive newlines to 2 (empty search_guidance leaves extra blank lines)
        if "user" in result:
            result["user"] = re.sub(r"\n{3,}", "\n\n", result["user"])

        return result

    # =========================================================================
    # Suppress default artifact feedback rendering
    # =========================================================================

    def _format_current_program(
        self,
        current_program: Union[Program, Dict[str, Program]],
        language: str,
    ) -> str:
        """Override to suppress artifacts["feedback"] from {current_program}.

        AdaEvolve renders evaluator feedback explicitly via _build_search_guidance
        into {search_guidance}, so we strip it here to avoid duplication.
        """
        # Remove feedback from artifacts so parent renderer skips it (rendered via search_guidance instead)
        if isinstance(current_program, dict):
            program = list(current_program.values())[0]
        else:
            program = current_program

        artifacts = getattr(program, "artifacts", None)
        saved_feedback = None
        if isinstance(artifacts, dict) and "feedback" in artifacts:
            saved_feedback = artifacts.pop("feedback")

        try:
            return super()._format_current_program(current_program, language)
        finally:
            if saved_feedback is not None and isinstance(artifacts, dict):
                artifacts["feedback"] = saved_feedback

    # =========================================================================
    # Search Guidance Assembly
    # =========================================================================

    def _build_search_guidance(
        self,
        current_program: Union[Program, Dict[str, Program]],
        context: Dict[str, Any],
    ) -> str:
        """
        Assemble all AdaEvolve-specific guidance sections into one string.

        Sections are included in priority order:
        1. Evaluator feedback (highest value — shows why parent fails)
        2. Attempt history (what the parent improved, + last 6 rejected mutations)
        3. Stagnation alert (when stuck for stagnation_window+ consecutive iterations)
        4. Paradigm breakthrough guidance (when globally stagnating, overrides stagnation)
        5. Sibling context (population-based mode; empty in hill-climber mode)
        6. Error retry context (when retrying after failure)
        """
        # Extract parent program from current_program dict
        if isinstance(current_program, dict):
            parent_program = list(current_program.values())[0]
        else:
            parent_program = current_program

        language = self.config.language or "python"
        paradigm = context.get("paradigm")
        siblings = context.get("siblings", [])
        rejected_attempts = context.get("rejected_attempts", [])
        error_context = context.get("error_context")
        iterations_since_improvement = context.get("iterations_since_improvement", 0)
        stagnation_window = self.context_config.stagnation_window

        sections: List[str] = []

        # 1. Evaluator feedback from parent artifacts (timeline ± CPU profile)
        feedback_section = self._format_evaluator_feedback(parent_program)
        if feedback_section:
            sections.append(feedback_section)

        # 2. Attempt history (what this parent replaced + what was tried and failed)
        history_section = self._format_attempt_history(parent_program, rejected_attempts)
        if history_section:
            sections.append(history_section)

        # 3. Stagnation alert (when stuck for stagnation_window+ iterations)
        if iterations_since_improvement >= stagnation_window and not paradigm:
            sections.append(self._format_stagnation_guidance(iterations_since_improvement))

        # 4. Paradigm breakthrough guidance
        if paradigm:
            sections.append(self._format_paradigm_guidance(paradigm, language))

        # 5. Sibling context (population-based mode; empty in hill-climber mode)
        if siblings:
            sibling_section = self._format_sibling_context(siblings, parent_program)
            if sibling_section:
                sections.append(sibling_section)

        # 6. Error retry context
        if error_context:
            sections.append(self._format_error_context(error_context))

        if not sections:
            return ""

        return "\n\n".join(sections)

    # =========================================================================
    # Section Formatters
    # =========================================================================

    @staticmethod
    def _format_diff_blocks(diffs: List, max_lines_per_block: int = 12) -> str:
        """Format SEARCH/REPLACE diff blocks, truncating long ones."""
        if not diffs:
            return ""
        parts = []
        for search_text, replace_text in diffs:
            search_lines = search_text.split("\n")
            replace_lines = replace_text.split("\n")
            if len(search_lines) > max_lines_per_block:
                search_text = "\n".join(search_lines[:max_lines_per_block]) + "\n  ... (truncated)"
            if len(replace_lines) > max_lines_per_block:
                replace_text = "\n".join(replace_lines[:max_lines_per_block]) + "\n  ... (truncated)"
            parts.append(f"<<<<<<< SEARCH\n{search_text}\n=======\n{replace_text}\n>>>>>>> REPLACE")
        return "\n".join(parts)

    @staticmethod
    def _format_attempt_history(
        parent_program: Program, rejected_attempts: List[Program]
    ) -> Optional[str]:
        """
        Format mutation history for the current parent program.

        Shows two things:
        1. What the parent itself replaced (its score improvement over its own parent)
        2. Rejected mutations that were tried from this parent and didn't improve,
           including the actual SEARCH/REPLACE diffs that were applied.
        """
        lines = ["## ATTEMPT HISTORY"]
        has_content = False

        # Show what the current parent improved from (case: parent was accepted)
        parent_metadata = getattr(parent_program, "metadata", {}) or {}
        prev_metrics = parent_metadata.get("parent_metrics", {})
        prev_score = prev_metrics.get("combined_score") if prev_metrics else None
        curr_score = (getattr(parent_program, "metrics", {}) or {}).get("combined_score")

        if prev_score is not None and curr_score is not None:
            delta = curr_score - prev_score
            changes = parent_metadata.get("changes", "")
            diffs = parent_metadata.get("diffs", [])
            lines.append(
                f"This program was accepted from its parent: {prev_score:.6f} → {curr_score:.6f} ({delta:+.4f})"
            )
            if changes:
                lines.append(f"What changed: {changes}")
            if diffs:
                diff_str = AdaEvolveContextBuilder._format_diff_blocks(diffs)
                lines.append(f"Changes that produced this improvement:\n{diff_str}")
            has_content = True

        # Show rejected mutations from this parent (up to 6, most recent last)
        if rejected_attempts:
            lines.append(
                f"\nPrevious mutations of this program that were REJECTED ({len(rejected_attempts)} attempts — try something different):"
            )
            for i, attempt in enumerate(rejected_attempts, 1):
                attempt_score = (getattr(attempt, "metrics", {}) or {}).get("combined_score")
                attempt_meta = getattr(attempt, "metadata", {}) or {}
                changes = attempt_meta.get("changes", "no description")
                diffs = attempt_meta.get("diffs", [])

                score_str = ""
                if attempt_score is not None and curr_score is not None:
                    delta = attempt_score - curr_score
                    score_str = f"score={attempt_score:.6f} ({delta:+.4f} vs current)"
                elif attempt_score is not None:
                    score_str = f"score={attempt_score:.6f}"

                lines.append(f"\n### Rejected attempt {i}: {score_str}")
                lines.append(f"Summary: {changes}")

                if diffs:
                    diff_str = AdaEvolveContextBuilder._format_diff_blocks(diffs)
                    lines.append(f"Changes applied:\n{diff_str}")

            has_content = True

        if not has_content:
            return None

        return "\n".join(lines)

    @staticmethod
    def _format_stagnation_guidance(iterations_since_improvement: int) -> str:
        """
        Format a stagnation alert when no improvement has been seen for several iterations.

        Shows category-level inspiration (not prescriptions) when deeply stuck.
        This is shown instead of the paradigm section when the search is locally stuck
        but the paradigm breakthrough system is not active.
        """
        base = (
            f"## IMPORTANT: STAGNATION — {iterations_since_improvement} ITERATIONS WITHOUT IMPROVEMENT\n\n"
            "Small tweaks to the current algorithm are clearly not working. "
            "You need a fundamentally different approach.\n\n"
            "Do NOT repeat variations of the rejected attempts above."
        )

        # After deeper stagnation, add non-prescriptive inspiration
        if iterations_since_improvement >= 10:
            base += (
                "\n\nFor inspiration — these are directions that sometimes unlock progress on scheduling "
                "problems, not instructions. Use them only if they suggest something genuinely different "
                "from what the current program does:\n"
                "- Restart the local search from a different initial solution (random restart, perturbation)\n"
                "- Try a completely different neighborhood (e.g. job-based moves instead of machine-based)\n"
                "- Use population-level recombination instead of single-solution search\n"
                "- Decompose the problem differently (e.g. solve machines independently then reconcile)\n"
                "- Change the acceptance criterion (e.g. allow worse solutions to escape local optima)\n\n"
                "Or ignore these entirely and try something you think will work."
            )

        return base

    def _format_evaluator_feedback(self, parent_program: Program) -> Optional[str]:
        """
        Format evaluator feedback from parent's artifacts.

        The evaluator may return diagnostic feedback (e.g. a solution timeline
        and CPU profile) in artifacts["feedback"]. This is injected into the
        prompt so the LLM can make targeted improvements instead of guessing.

        The CPU breakdown section is included only when show_cpu_profile=true
        in the prompt config, since it can mislead the LLM into micro-optimising
        the eval kernel rather than improving the search strategy.
        """
        artifacts = getattr(parent_program, "artifacts", None)
        if not artifacts:
            return None

        feedback = artifacts.get("feedback")
        if not feedback or not isinstance(feedback, str):
            return None

        # Optionally strip the CPU profile section
        if not self.context_config.show_cpu_profile:
            cpu_marker = "\n\n### CPU Profile"
            cpu_idx = feedback.find(cpu_marker)
            if cpu_idx != -1:
                feedback = feedback[:cpu_idx]

        feedback = feedback.strip()
        if not feedback:
            return None

        # Truncate very long feedback to keep prompt focused
        max_len = 2000
        if len(feedback) > max_len:
            feedback = feedback[:max_len] + "\n... (truncated)"

        return (
            "## RUNTIME PROFILE\n\n"
            f"{feedback}"
        )

    @staticmethod
    def _format_paradigm_guidance(paradigm: Dict[str, Any], language: str) -> str:
        """
        Format paradigm breakthrough guidance for the LLM.

        Uses different framing for prompt optimization vs code optimization.
        """
        is_prompt_opt = (language or "").lower() in ("text", "prompt")

        idea = paradigm.get("idea", "N/A")
        description = paradigm.get("description", "N/A")
        target = paradigm.get("what_to_optimize", "score")
        cautions = paradigm.get("cautions", "N/A")
        approach_type = paradigm.get("approach_type", "N/A")

        if is_prompt_opt:
            header = "## BREAKTHROUGH STRATEGY - APPLY THIS"
            intro = "The search has stagnated globally. You MUST apply this breakthrough prompt strategy:"
            fields = (
                f"**STRATEGY:** {idea}\n\n"
                f"**HOW TO APPLY:**\n{description}\n\n"
                f"**TARGET:** {target}\n\n"
                f"**CAUTIONS:** {cautions}\n\n"
                f"**APPROACH TYPE:** {approach_type}"
            )
            critical_bullets = (
                "- You MUST rewrite the prompt using this strategy\n"
                "- The strategy must be reflected in the actual prompt structure and content\n"
                "- Keep the prompt clear and well-structured\n"
                "- Do not add unnecessary verbosity — every sentence should serve a purpose\n"
                "- Ensure the prompt still addresses the core task"
            )
        else:
            header = "## BREAKTHROUGH IDEA - IMPLEMENT THIS"
            intro = "The search has stagnated globally. You MUST implement this breakthrough idea:"
            fields = (
                f"**IDEA:** {idea}\n\n"
                f"**HOW TO IMPLEMENT:**\n{description}\n\n"
                f"**TARGET METRIC:** {target}\n\n"
                f"**CAUTIONS:** {cautions}\n\n"
                f"**APPROACH TYPE:** {approach_type}"
            )
            critical_bullets = (
                "- You MUST implement the breakthrough idea\n"
                "- Ensure the paradigm is actually used in your implementation (not just mentioned in comments)\n"
                "- Correctness is essential - your implementation must be correct and functional\n"
                "- Verify output format matches evaluator requirements\n"
                "- Make purposeful changes that implement the idea\n"
                "- Test your implementation logic carefully"
            )

        return f"{header}\n\n{intro}\n\n{fields}\n\n**CRITICAL:**\n{critical_bullets}"

    @staticmethod
    def _format_sibling_context(siblings: List[Program], parent_program: Program) -> Optional[str]:
        """
        Format sibling context showing previous mutations of the parent.

        Shows what mutations have been tried before, whether they improved
        or regressed, so the LLM can avoid repeating failed approaches.
        """
        if not siblings:
            return None

        parent_fitness = get_score(getattr(parent_program, "metrics", {}))

        improved, regressed, unchanged = 0, 0, 0
        entries: List[str] = []

        for i, child in enumerate(siblings, 1):
            child_fitness = get_score(getattr(child, "metrics", {}))
            delta = child_fitness - parent_fitness

            if delta > 0.001:
                status = "IMPROVED"
                improved += 1
            elif delta < -0.001:
                status = "REGRESSED"
                regressed += 1
            else:
                status = "NO CHANGE"
                unchanged += 1

            entries.append(
                f"  {i}. {parent_fitness:.6f} -> {child_fitness:.6f} " f"({delta:+.4f}) [{status}]"
            )

        lines = [
            "## PREVIOUS ATTEMPTS ON THIS PARENT",
            f"Summary: {improved} improved, {unchanged} unchanged, {regressed} regressed",
            *entries,
            "Avoid repeating approaches that didn't work.",
        ]
        return "\n".join(lines)

    @staticmethod
    def _format_error_context(error_context: str) -> str:
        """Format retry error context."""
        return (
            "## RETRY CONTEXT\n"
            f"Previous attempt failed with error:\n```\n{error_context}\n```\n"
            "Please fix this issue in your response."
        )
