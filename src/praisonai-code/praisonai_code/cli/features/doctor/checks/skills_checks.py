"""
Skills checks for the Doctor CLI module.

Validates Agent Skills configurations and manifests.
"""

from pathlib import Path

from ..models import (
    CheckCategory,
    CheckResult,
    CheckStatus,
    CheckSeverity,
    DoctorConfig,
)
from ..registry import register_check


def _find_skills_dirs() -> list:
    """Find the skills directories the *runtime* actually loads from.

    This used to be its own hard-coded list starting at ``./.praison/skills``,
    while ``praisonai skills list`` loads ``./.praisonai/skills`` (via
    ``praisonaiagents.paths.get_project_data_dir``). With both directories
    populated, `skills list` showed one skill and `doctor` reported and
    validated a different one -- doctor was checking a directory nothing reads,
    and its empty state told users to create it.

    The locations are now derived from the same ``praisonaiagents.paths``
    helpers the skill loader itself uses, so the two cannot disagree again.
    Only the *parent* directories are listed (project, ``.claude``, user):
    the loader's remote-skill cache entries are individual skills rather than
    directories of skills, and doctor's per-entry validation walks children.
    """
    locations = []
    try:
        from praisonaiagents.paths import get_project_data_dir, get_skills_dir

        locations = [
            get_project_data_dir() / "skills",
            Path.cwd() / ".claude" / "skills",
            get_skills_dir(),
        ]
    except Exception:  # noqa: BLE001 - core package is optional
        from praisonai_code.cli.configuration.paths import (
            PROJECT_DATA_DIRNAME,
            home_root,
        )

        locations = [
            Path.cwd() / PROJECT_DATA_DIRNAME / "skills",
            Path.cwd() / ".claude" / "skills",
            home_root() / "skills",
        ]

    found = []
    for loc in locations:
        if loc.exists() and loc.is_dir() and str(loc) not in found:
            found.append(str(loc))

    return found


def _skills_dir_hint() -> str:
    """The directory to tell users to create -- the one the runtime reads."""
    from praisonai_code.cli.configuration.paths import PROJECT_DATA_DIRNAME

    return f"{PROJECT_DATA_DIRNAME}/skills/"


def _validate_skill_dir(skill_path: Path) -> dict:
    """Validate a single skill directory."""
    result = {"valid": False, "errors": [], "warnings": []}
    
    skill_md = skill_path / "SKILL.md"
    if not skill_md.exists():
        result["errors"].append("Missing SKILL.md")
        return result
    
    try:
        content = skill_md.read_text(encoding="utf-8")
        
        # Check for YAML frontmatter
        if not content.startswith("---"):
            result["errors"].append("SKILL.md missing YAML frontmatter")
            return result
        
        # Parse frontmatter
        parts = content.split("---", 2)
        if len(parts) < 3:
            result["errors"].append("Invalid YAML frontmatter format")
            return result
        
        try:
            import yaml
            frontmatter = yaml.safe_load(parts[1])
            
            # Check required fields
            if not frontmatter.get("name"):
                result["errors"].append("Missing 'name' in frontmatter")
            if not frontmatter.get("description"):
                result["errors"].append("Missing 'description' in frontmatter")
            
            # Check name format
            name = frontmatter.get("name", "")
            if name and not name.replace("-", "").replace("_", "").isalnum():
                result["warnings"].append(f"Name '{name}' should be alphanumeric with hyphens")
            
            if not result["errors"]:
                result["valid"] = True
                result["name"] = name
                result["description"] = frontmatter.get("description", "")[:100]
            
        except Exception as e:
            result["errors"].append(f"YAML parse error: {e}")
    
    except Exception as e:
        result["errors"].append(f"Cannot read SKILL.md: {e}")
    
    return result


@register_check(
    id="skills_dirs",
    title="Skills Directories",
    description="Check for skills directories",
    category=CheckCategory.SKILLS,
    severity=CheckSeverity.INFO,
)
def check_skills_dirs(config: DoctorConfig) -> CheckResult:
    """Check for skills directories."""
    dirs = _find_skills_dirs()
    
    if config.path:
        # Check specific path
        path = Path(config.path)
        if path.exists():
            dirs = [str(path)]
        else:
            return CheckResult(
                id="skills_dirs",
                title="Skills Directories",
                category=CheckCategory.SKILLS,
                status=CheckStatus.FAIL,
                message=f"Specified path not found: {config.path}",
            )
    
    if dirs:
        return CheckResult(
            id="skills_dirs",
            title="Skills Directories",
            category=CheckCategory.SKILLS,
            status=CheckStatus.PASS,
            message=f"Found {len(dirs)} skills directory(ies)",
            details=", ".join(dirs),
            metadata={"directories": dirs},
        )
    else:
        return CheckResult(
            id="skills_dirs",
            title="Skills Directories",
            category=CheckCategory.SKILLS,
            status=CheckStatus.SKIP,
            message="No skills directories found (optional)",
            details=f"Create {_skills_dir_hint()} to add agent skills",
        )


@register_check(
    id="skills_valid",
    title="Skills Validation",
    description="Validate installed skills",
    category=CheckCategory.SKILLS,
    severity=CheckSeverity.MEDIUM,
    dependencies=["skills_dirs"],
)
def check_skills_valid(config: DoctorConfig) -> CheckResult:
    """Validate installed skills."""
    dirs = _find_skills_dirs()
    
    if config.path:
        path = Path(config.path)
        if path.exists():
            dirs = [str(path)]
    
    if not dirs:
        return CheckResult(
            id="skills_valid",
            title="Skills Validation",
            category=CheckCategory.SKILLS,
            status=CheckStatus.SKIP,
            message="No skills to validate",
        )
    
    valid_skills = []
    invalid_skills = []
    
    for dir_path in dirs:
        skills_dir = Path(dir_path)
        for skill_path in skills_dir.iterdir():
            if skill_path.is_dir() and not skill_path.name.startswith("."):
                result = _validate_skill_dir(skill_path)
                if result["valid"]:
                    valid_skills.append(result.get("name", skill_path.name))
                else:
                    invalid_skills.append(f"{skill_path.name}: {'; '.join(result['errors'])}")
    
    total = len(valid_skills) + len(invalid_skills)
    
    if total == 0:
        return CheckResult(
            id="skills_valid",
            title="Skills Validation",
            category=CheckCategory.SKILLS,
            status=CheckStatus.SKIP,
            message="No skills found in directories",
        )
    
    if invalid_skills:
        return CheckResult(
            id="skills_valid",
            title="Skills Validation",
            category=CheckCategory.SKILLS,
            status=CheckStatus.WARN,
            message=f"{len(valid_skills)}/{total} skills valid",
            details="; ".join(invalid_skills[:3]) + ("..." if len(invalid_skills) > 3 else ""),
            metadata={"valid": valid_skills, "invalid": invalid_skills},
        )
    else:
        return CheckResult(
            id="skills_valid",
            title="Skills Validation",
            category=CheckCategory.SKILLS,
            status=CheckStatus.PASS,
            message=f"All {total} skill(s) valid",
            metadata={"valid": valid_skills},
        )


@register_check(
    id="skills_praisonai_integration",
    title="PraisonAI Skills Integration",
    description="Check PraisonAI skills module",
    category=CheckCategory.SKILLS,
    severity=CheckSeverity.LOW,
)
def check_skills_praisonai_integration(config: DoctorConfig) -> CheckResult:
    """Check PraisonAI skills module."""
    try:
        from praisonaiagents.skills import SkillManager
        return CheckResult(
            id="skills_praisonai_integration",
            title="PraisonAI Skills Integration",
            category=CheckCategory.SKILLS,
            status=CheckStatus.PASS,
            message="PraisonAI skills module available",
        )
    except ImportError as e:
        return CheckResult(
            id="skills_praisonai_integration",
            title="PraisonAI Skills Integration",
            category=CheckCategory.SKILLS,
            status=CheckStatus.SKIP,
            message="Skills module not available",
            details=str(e),
        )


@register_check(
    id="skills_capabilities",
    title="Skills Capability Requirements",
    description="Check skill capability requirements and enforcement",
    category=CheckCategory.SKILLS,
    severity=CheckSeverity.MEDIUM,
    dependencies=["skills_praisonai_integration"],
)
def check_skills_capabilities(config: DoctorConfig) -> CheckResult:
    """Check skill capability requirements."""
    try:
        from praisonaiagents.skills import SkillManager
        from praisonaiagents.skills.capability_validator import EnforcementLevel
        
        # Initialize skill manager
        manager = SkillManager()
        
        # Discover skills
        discovered = manager.discover(include_defaults=True)
        if discovered == 0:
            return CheckResult(
                id="skills_capabilities",
                title="Skills Capability Requirements", 
                category=CheckCategory.SKILLS,
                status=CheckStatus.SKIP,
                message="No skills found to check",
            )
        
        # Get diagnostics for all skills
        diagnostics = manager.get_skills_diagnostics()
        
        active_count = 0
        degraded_count = 0
        unavailable_count = 0
        issues = []
        
        for skill_name, result in diagnostics.items():
            if result.state.value == "active":
                active_count += 1
            elif result.state.value == "degraded":
                degraded_count += 1
                issues.extend([f"{skill_name}: {w}" for w in result.warnings[:2]])
            elif result.state.value == "unavailable":
                unavailable_count += 1
                issues.extend([f"{skill_name}: {e}" for e in result.errors[:2]])
        
        total = active_count + degraded_count + unavailable_count
        
        # Determine status
        enforcement_level = manager._validator.enforcement_level
        
        if unavailable_count == 0 and degraded_count == 0:
            status = CheckStatus.PASS
            message = f"All {total} skill(s) have requirements satisfied"
        elif unavailable_count > 0 and enforcement_level == EnforcementLevel.STRICT:
            status = CheckStatus.FAIL
            message = f"{unavailable_count}/{total} skills unavailable (strict enforcement)"
        elif unavailable_count > 0 or degraded_count > 0:
            status = CheckStatus.WARN
            message = f"{active_count}/{total} skills fully available, {degraded_count} degraded, {unavailable_count} unavailable"
        else:
            status = CheckStatus.PASS
            message = f"Skills capability check completed"
        
        details = "; ".join(issues[:5]) + ("..." if len(issues) > 5 else "") if issues else None
        
        metadata = {
            "total_skills": total,
            "active": active_count,
            "degraded": degraded_count,
            "unavailable": unavailable_count,
            "enforcement_level": enforcement_level.value,
            "sample_issues": issues[:10]
        }
        
        return CheckResult(
            id="skills_capabilities",
            title="Skills Capability Requirements",
            category=CheckCategory.SKILLS,
            status=status,
            message=message,
            details=details,
            metadata=metadata,
        )
        
    except ImportError as e:
        return CheckResult(
            id="skills_capabilities",
            title="Skills Capability Requirements",
            category=CheckCategory.SKILLS,
            status=CheckStatus.SKIP,
            message="Skills capability validation not available",
            details=str(e),
        )
