# Contributing to Traffic Signal Control System

We welcome contributions to the Traffic Signal Control System! This document provides guidelines for contributing to the project.

## Getting Started

1. **Fork the Repository**
   - Fork the project on GitHub
   - Clone your fork locally

2. **Set Up Development Environment**
   ```bash
   git clone https://github.com/yourusername/traffic-signal-control.git
   cd traffic-signal-control
   pip install -r requirements.txt
   pip install -r requirements-dev.txt  # Development dependencies
   ```

3. **Run Tests**
   ```bash
   python test_system.py
   ```

## Development Workflow

### Branch Naming Convention

- `feature/description` - New features
- `bugfix/description` - Bug fixes
- `hotfix/description` - Critical fixes
- `docs/description` - Documentation updates

### Making Changes

1. **Create a Branch**
   ```bash
   git checkout -b feature/your-feature-name
   ```

2. **Make Your Changes**
   - Write clean, readable code
   - Follow the existing code style
   - Add tests for new functionality
   - Update documentation as needed

3. **Test Your Changes**
   ```bash
   python test_system.py
   python -m pytest tests/  # If using pytest
   ```

4. **Commit Your Changes**
   ```bash
   git add .
   git commit -m "Add: Brief description of your changes"
   ```

## Code Style Guidelines

### Python Code Style

We follow PEP 8 with some modifications:

- **Line Length**: 88 characters (Black formatter default)
- **Imports**: Use absolute imports, group by standard library, third-party, local
- **Docstrings**: Use Google-style docstrings
- **Type Hints**: Use type hints for function parameters and return values

### Example Code Style

```python
from typing import Dict, List, Optional, Tuple
import numpy as np
from agents.base_agent import BaseAgent


class ExampleAgent(BaseAgent):
    """
    Example agent implementation.
    
    Args:
        state_size: Size of the state space
        action_size: Size of the action space
        config: Optional configuration dictionary
    """
    
    def __init__(
        self, 
        state_size: int, 
        action_size: int, 
        config: Optional[Dict] = None
    ):
        super().__init__(state_size, action_size)
        self.config = config or self._get_default_config()
    
    def act(self, state: np.ndarray, training: bool = True) -> int:
        """
        Choose an action based on the current state.
        
        Args:
            state: Current environment state
            training: Whether the agent is in training mode
            
        Returns:
            Selected action
        """
        # Implementation here
        pass
```

### JavaScript/HTML Style

- Use 2 spaces for indentation
- Use semicolons
- Use camelCase for variables and functions
- Use meaningful variable names

## Testing Guidelines

### Writing Tests

1. **Unit Tests**: Test individual components
2. **Integration Tests**: Test component interactions
3. **Performance Tests**: Test system performance

### Test Structure

```python
import unittest
from your_module import YourClass


class TestYourClass(unittest.TestCase):
    """Test cases for YourClass."""
    
    def setUp(self):
        """Set up test fixtures before each test method."""
        self.instance = YourClass()
    
    def test_functionality(self):
        """Test specific functionality."""
        result = self.instance.method()
        self.assertEqual(result, expected_value)
    
    def tearDown(self):
        """Clean up after each test method."""
        pass
```

### Running Tests

```bash
# Run all tests
python test_system.py

# Run specific test class
python -m unittest test_system.TestTrafficEnvironment

# Run with coverage
pip install coverage
coverage run test_system.py
coverage report
```

## Documentation Guidelines

### Code Documentation

- **Classes**: Document purpose, parameters, and usage
- **Methods**: Document parameters, return values, and side effects
- **Complex Logic**: Add inline comments explaining the approach

### README Updates

When adding new features:
1. Update the feature list
2. Add usage examples
3. Update installation instructions if needed

### API Documentation

For new API endpoints:
```python
@app.route('/api/new-endpoint')
def new_endpoint():
    """
    New API endpoint description.
    
    Returns:
        JSON response with endpoint data
        
    Example:
        GET /api/new-endpoint
        Response: {"status": "success", "data": {...}}
    """
    pass
```

## Contribution Types

### Bug Reports

When reporting bugs, please include:
- **Description**: Clear description of the issue
- **Steps to Reproduce**: Detailed steps to reproduce the bug
- **Expected Behavior**: What you expected to happen
- **Actual Behavior**: What actually happened
- **Environment**: OS, Python version, dependencies
- **Screenshots**: If applicable

### Feature Requests

For new features, please provide:
- **Use Case**: Why is this feature needed?
- **Description**: Detailed description of the feature
- **Implementation Ideas**: Any thoughts on implementation
- **Alternatives**: Alternative solutions considered

### Code Contributions

#### New Algorithms

When adding new RL algorithms:
1. Create a new file in `agents/` directory
2. Inherit from base agent class
3. Implement required methods
4. Add comprehensive tests
5. Update documentation

#### New Features

For dashboard features:
1. Add backend API endpoints
2. Create frontend components
3. Add real-time updates if needed
4. Test across different browsers

#### Performance Improvements

1. Profile the code to identify bottlenecks
2. Implement optimizations
3. Add performance tests
4. Document performance gains

## Review Process

### Pull Request Guidelines

1. **Title**: Clear, descriptive title
2. **Description**: Detailed description of changes
3. **Testing**: Evidence that changes work
4. **Documentation**: Updated documentation if needed

### Pull Request Template

```markdown
## Description
Brief description of changes

## Type of Change
- [ ] Bug fix
- [ ] New feature
- [ ] Breaking change
- [ ] Documentation update

## Testing
- [ ] Tests pass locally
- [ ] Added new tests for new functionality
- [ ] Manual testing completed

## Checklist
- [ ] Code follows style guidelines
- [ ] Self-review completed
- [ ] Documentation updated
- [ ] No breaking changes (or clearly documented)
```

### Review Criteria

Reviewers will check for:
- **Functionality**: Does the code work as intended?
- **Style**: Does it follow project conventions?
- **Tests**: Are there adequate tests?
- **Documentation**: Is it properly documented?
- **Performance**: Does it impact system performance?

## Development Setup

### Development Dependencies

```bash
pip install -r requirements-dev.txt
```

Contents of `requirements-dev.txt`:
```
pytest>=6.0
pytest-cov>=2.0
black>=21.0
flake8>=3.8
mypy>=0.800
pre-commit>=2.0
```

### Pre-commit Hooks

Set up pre-commit hooks to ensure code quality:

```bash
pre-commit install
```

Create `.pre-commit-config.yaml`:
```yaml
repos:
  - repo: https://github.com/psf/black
    rev: 21.9b0
    hooks:
      - id: black
  - repo: https://github.com/pycqa/flake8
    rev: 3.9.2
    hooks:
      - id: flake8
  - repo: https://github.com/pre-commit/mirrors-mypy
    rev: v0.910
    hooks:
      - id: mypy
```

### IDE Configuration

#### VS Code Settings

Create `.vscode/settings.json`:
```json
{
    "python.formatting.provider": "black",
    "python.linting.enabled": true,
    "python.linting.flake8Enabled": true,
    "python.linting.mypyEnabled": true,
    "editor.formatOnSave": true
}
```

## Community Guidelines

### Code of Conduct

- Be respectful and inclusive
- Focus on constructive feedback
- Help newcomers learn
- Acknowledge contributions

### Communication

- **Issues**: Use GitHub issues for bugs and feature requests
- **Discussions**: Use GitHub discussions for questions and ideas
- **Pull Requests**: Use PR comments for code-specific discussions

## Recognition

Contributors will be recognized in:
- README.md contributors section
- Release notes for significant contributions
- Special recognition for major features

## Getting Help

If you need help:
1. Check existing documentation
2. Search existing issues
3. Create a new issue with the "question" label
4. Join community discussions

Thank you for contributing to the Traffic Signal Control System! 🚦