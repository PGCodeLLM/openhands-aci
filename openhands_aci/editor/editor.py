import logging
import json
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Literal, get_args, Callable
import ast
import logging

from ast_grep_py import SgRoot
from binaryornot.check import is_binary

from openhands_aci.linter import DefaultLinter
from openhands_aci.utils.shell import run_shell_cmd
from openhands_aci.utils.dym import did_you_mean

from .config import SNIPPET_CONTEXT_WINDOW
from .encoding import EncodingManager, with_encoding
from .exceptions import (
    EditorToolParameterInvalidError,
    EditorToolParameterMissingError,
    FileValidationError,
    ToolError,
)
from .history import FileHistoryManager
from .md_converter import MarkdownConverter  # type: ignore
from .prompts import (
    BINARY_FILE_CONTENT_TRUNCATED_NOTICE,
    DIRECTORY_CONTENT_TRUNCATED_NOTICE,
    TEXT_FILE_CONTENT_TRUNCATED_NOTICE,
)
from .results import CLIResult, maybe_truncate

Command = Literal[
    'view',
    'create',
    'str_replace',
    'insert',
    'undo_edit',
]


logger = logging.getLogger("openhands")  # other loggers level is not set with DEBUG parameter


class OHEditor:
    """
    An filesystem editor tool that allows the agent to
    - view
    - create
    - navigate
    - edit files
    The tool parameters are defined by Anthropic and are not editable.

    Original implementation: https://github.com/anthropics/anthropic-quickstarts/blob/main/computer-use-demo/computer_use_demo/tools/edit.py
    """

    TOOL_NAME = 'oh_editor'
    MAX_FILE_SIZE_MB = 10  # Maximum file size in MB
    SUPPORTED_BINARY_EXTENSIONS = [
        # Office files
        '.docx',
        '.xlsx',
        '.pptx',
        '.pdf',
        # Audio files
        '.mp3',
        '.wav',
        '.m4a',
        '.flac',
    ]

    def __init__(
        self,
        max_file_size_mb: int | None = None,
        workspace_root: str | None = None,
    ):
        """Initialize the editor.

        Args:
            max_file_size_mb: Maximum file size in MB. If None, uses the default MAX_FILE_SIZE_MB.
            workspace_root: Root directory that serves as the current working directory for relative path
                           suggestions. Must be an absolute path. If None, no path suggestions will be
                           provided for relative paths.
        """
        self._linter = DefaultLinter()
        self._history_manager = FileHistoryManager(max_history_per_file=10)
        self._max_file_size = (
            (max_file_size_mb or self.MAX_FILE_SIZE_MB) * 1024 * 1024
        )  # Convert to bytes

        # Initialize encoding manager
        self._encoding_manager = EncodingManager()

        # Initialize Markdown converter
        self._markdown_converter = MarkdownConverter()

        # Set cwd (current working directory) if workspace_root is provided
        if workspace_root is not None:
            workspace_path = Path(workspace_root)
            # Ensure workspace_root is an absolute path
            if not workspace_path.is_absolute():
                raise ValueError(
                    f'workspace_root must be an absolute path, got: {workspace_root}'
                )
            self._cwd = workspace_path
        else:
            self._cwd = None  # type: ignore

    def __call__(
        self,
        *,
        command: Command,
        path: str,
        file_text: str | None = None,
        view_range: list[int] | None = None,
        old_str: str | None = None,
        new_str: str | None = None,
        insert_line: int | None = None,
        enable_linting: bool = False,
        **kwargs,
    ) -> CLIResult:
        _path = Path(path)
        self.validate_path(command, _path)
        if command == 'view':
            return self.view(_path, view_range)
        elif command == 'create':
            if file_text is None:
                raise EditorToolParameterMissingError(command, 'file_text')
            self.write_file(_path, file_text)
            self._history_manager.add_history(_path, file_text)
            return CLIResult(
                path=str(_path),
                new_content=file_text,
                prev_exist=False,
                output=f'File created successfully at: {_path}',
            )
        elif command == 'str_replace':
            if old_str is None:
                raise EditorToolParameterMissingError(command, 'old_str')
            if new_str == old_str:
                raise EditorToolParameterInvalidError(
                    'new_str',
                    new_str,
                    'No replacement was performed. `new_str` and `old_str` must be different.',
                )
            return self.str_replace(_path, old_str, new_str, enable_linting)
        elif command == 'insert':
            if insert_line is None:
                raise EditorToolParameterMissingError(command, 'insert_line')
            if new_str is None:
                raise EditorToolParameterMissingError(command, 'new_str')
            return self.insert(_path, insert_line, new_str, enable_linting)
        elif command == 'undo_edit':
            return self.undo_edit(_path)

        raise ToolError(
            f'Unrecognized command {command}. The allowed commands for the {self.TOOL_NAME} tool are: {", ".join(get_args(Command))}'
        )

    @with_encoding
    def _count_lines(self, path: Path, encoding: str = 'utf-8') -> int:
        """
        Count the number of lines in a file safely.

        Args:
            path: Path to the file
            encoding: The encoding to use when reading the file (auto-detected by decorator)

        Returns:
            The number of lines in the file
        """
        with open(path, encoding=encoding) as f:
            return sum(1 for _ in f)

    @with_encoding
    def str_replace(
        self,
        path: Path,
        old_str: str,
        new_str: str | None,
        enable_linting: bool,
        enable_dym_high_ratio: bool = False,
        encoding: str = 'utf-8',
    ) -> CLIResult:
        """
        Implement the str_replace command, which replaces old_str with new_str in the file content.

        Args:
            path: Path to the file
            old_str: String to replace
            new_str: Replacement string
            enable_linting: Whether to run linting on the changes
            enable_dym: Whether to use "Did You Mean" functionality for fuzzy matching
            encoding: The encoding to use (auto-detected by decorator)
        """
        self.validate_file(path)
        new_str = new_str or ''

        # Read the entire file first to handle both single-line and multi-line replacements
        file_content = self.read_file(path)

        # Tracking the strategy for logging
        strategy = "plain"
        occurrences = self._find_all_occurrences(old_str, file_content)

        if not occurrences:
            # We found no occurrences, possibly because of extra white spaces at either the front or back of the string.
            # Remove the white spaces and try again.
            strategy = "strip"
            old_str = old_str.strip("\n")
            new_str = new_str.strip("\n")

            old_str_stripped = old_str.strip()
            new_str_stripped = new_str.strip()
            occurrences = self._find_all_occurrences(old_str_stripped, file_content)
            if occurrences:
                old_str = old_str_stripped
                new_str = new_str_stripped
        
        # this is used by different strategies to append a note to the `did not appear verbatim` error message to guide the model
        verbatim_error_notes = ""

        if not occurrences:
            strategy = "ignorance"
            patterns = [
                r"^[^\S\r\n]*$\n|\n$(?!\n)",  # blank lines (containing only whitespaces)
            ]
            if path.suffix == '.py':
                patterns.extend([
                    r"^[^\S\r\n]*#.*\n|[^\S\r\n]*#.*",  # comments (with leading whitespace) - entire line or at the end
                    r'(?<=:)\s*"""[\s\S]*?"""',  # docstrings
                    r"[^\S\r\n]+$",  # trailing whitespaces
                ])
            transform_pattern = r'(def [^\(]+?\([^\)]*?\)[^:]*?:)\n[^\S\n\r]*"(?!").+"'  # docstring enclosed single double quotations 
            transformer = lambda s: re.sub(transform_pattern, r'\1', s, flags=re.MULTILINE)
            occurrences = self._find_occurrences_with_ignorance(file_content, old_str, patterns, old_str_transform=transformer)

        if not occurrences:
            # We found no occurrences, possibly because of multiple spaces or tabs in between words.
            # Use AST-based search to find a match.
            strategy = "ast"
            try:
                occurrences_ast = SgRoot(file_content, "python").root().find_all(pattern=old_str)
                candidate_occurrences = [
                    (
                        node.range().start.line + 1,  # line number
                        node.text(),  # matched text
                        node.range().start.index,  # start position
                    )
                    for node in occurrences_ast
                ]
                if len(candidate_occurrences) == 1:
                    replacement_line, matched_text, idx = candidate_occurrences[0]
                    # check for syntax errors
                    _, syntax_error = self._replace_and_check_syntax(file_content, matched_text, new_str, idx, path)
                    if syntax_error:
                        if path.suffix == '.py':
                            try:
                                # if any syntax error, try to align the new_str lines
                                candidate_new_str = self._align_new_str(file_content, occurrences_ast[0], new_str)
                                _, syntax_error = self._replace_and_check_syntax(file_content, matched_text, candidate_new_str, idx, path)
                                if not syntax_error:
                                    occurrences = candidate_occurrences
                                    new_str = candidate_new_str
                            except:
                                logger.debug("warn - passing alignment exception")
                                pass
                    else:
                        occurrences = candidate_occurrences

            except RuntimeError as e:
                logger.debug(f"AST parsing failed with error: {e}")
                # TODO: resolve these issues
        
        if not occurrences:
            strategy = "indent_shift"
            # We found no occurrences, possibly because of indentation shifts.
            # find minimum indent amount in old_str, ignoring empty lines
            min_indent = min([len(line) - len(line.lstrip()) for line in old_str.splitlines() if line.strip() != ""])
            for shift in range(max(-min_indent, -12), 13):
                if shift == 0:
                    continue
                adjusted_old_str = self._shift_indent(old_str, shift)
                candidate_occurrences = self._find_all_occurrences(adjusted_old_str, file_content)
                if candidate_occurrences:
                    adjusted_new_str = self._shift_indent(new_str, shift)
                    _, syntax_error = self._replace_and_check_syntax(file_content, adjusted_old_str, adjusted_new_str, file_content.find(adjusted_old_str), path)
                    if not syntax_error:
                        old_str = adjusted_old_str
                        new_str = adjusted_new_str
                        occurrences = candidate_occurrences
                        break
                    else:
                        logger.debug("indent shift - syntax error after replacement")

        if not occurrences:
            # we try to find closest match using diff - DYM: Did You Mean this? - this should be the last strategy
            strategy = "dym"
            source_lines = file_content.splitlines()
            # stripping empty lines at the beginning and end to improve matching
            search_lines = old_str.strip("\n").splitlines()
            result = did_you_mean(source_lines, search_lines)
            if result:
                dym_log_format = "===EDITOR-STR-REPLACE-DYM-START===\n{}\n===EDITOR-STR-REPLACE-DYM-END==="
                dym_range, ratios, _ = result
                match_candidate = "\n".join(source_lines[dym_range.start: dym_range.end])
                low_ratio = True
                if enable_dym_high_ratio and ratios[0] > 0.9 and (ratios[1] is None or ratios[1] > 0.9) and (ratios[2] is None or ratios[2] > 0.9):
                    # this is disabled by default - the effectiveness is not ensured yet and the thresholds are not optimized
                    candidate_occurrences = [(dym_range.start + 1, match_candidate, file_content.find(match_candidate))]
                    _, syntax_error = self._replace_and_check_syntax(file_content, match_candidate, new_str, file_content.find(match_candidate), path)
                    if not syntax_error:
                        occurrences = candidate_occurrences
                        low_ratio = False
                    else:
                        candidate_new_str = None
                        try:
                            candidate_new_str = self._align_new_str(file_content, candidate_occurrences[0], new_str)
                        except:
                            logger.debug(dym_log_format.format("warn - passing alignment exception"))
                        if candidate_new_str:
                            _, syntax_error = self._replace_and_check_syntax(file_content, match_candidate, candidate_new_str, file_content.find(match_candidate), path)
                            if not syntax_error:
                                new_str = candidate_new_str
                                occurrences = candidate_occurrences
                                low_ratio = False
                            else:
                                logger.debug(dym_log_format.format("high ratio - syntax error"))

                if low_ratio:
                    logger.debug(dym_log_format.format("low ratio"))
                    verbatim_error_notes += f" The closest match we found is the following snippet:\n```\n{match_candidate}\n```\nIf this is what you want to replace, call str_replace_editor again and provide the snippet verbatim."

        if not occurrences:
            strategy = "none"

        json_log = json.dumps({
            "path": str(path),
            "old_str": old_str,
            "new_str": new_str,
            "strategy": strategy,
            "file_content": file_content,
        })
        logger.debug(f"===EDITOR-STR-REPLACE-LOG-START===\n{json_log}\n===EDITOR-STR-REPLACE-LOG-END===")

        if not occurrences:
            msg = f'No replacement was performed, old_str `{old_str}` did not appear verbatim in {path}.'
            if verbatim_error_notes:
                msg += verbatim_error_notes
            raise ToolError(msg)
        if len(occurrences) > 1:
            line_numbers = sorted(set(line for line, _, _ in occurrences))
            raise ToolError(
                f'No replacement was performed. Multiple occurrences of old_str `{old_str}` in lines {line_numbers}. Please ensure it is unique.'
            )

        # We found exactly one occurrence
        replacement_line, matched_text, idx = occurrences[0]

        # Create new content by replacing just the matched text
        new_file_content, syntax_error = self._replace_and_check_syntax(file_content, matched_text, new_str, idx, path)
        syn_status_log_format = "===EDITOR-STR-REPLACE-SYNTAX-STATUS-START===\n{}\n===EDITOR-STR-REPLACE-SYNTAX-STATUS-END==="
        if not syntax_error:
            logger.debug(syn_status_log_format.format("valid"))
        else:
            logger.debug(syn_status_log_format.format("invalid"))
            raise ToolError(
                f'No replacement was performed. Replacement would introduce a syntax error in {path}: {syntax_error.msg} at line {syntax_error.lineno}, column {syntax_error.offset}. Please review your replacement and try again.'
            ) from None

        # Write the new content to the file
        self.write_file(path, new_file_content)

        # Save the content to history
        self._history_manager.add_history(path, file_content)

        # Create a snippet of the edited section
        start_line = max(0, replacement_line - SNIPPET_CONTEXT_WINDOW)
        end_line = replacement_line + SNIPPET_CONTEXT_WINDOW + new_str.count('\n')

        # Read just the snippet range
        snippet = self.read_file(path, start_line=start_line + 1, end_line=end_line)

        # Prepare the success message
        success_message = f'The file {path} has been edited. '
        success_message += self._make_output(
            snippet, f'a snippet of {path}', start_line + 1
        )

        if enable_linting:
            # Run linting on the changes
            lint_results = self._run_linting(file_content, new_file_content, path)
            success_message += '\n' + lint_results + '\n'

        success_message += 'Review the changes and make sure they are as expected. Edit the file again if necessary.'
        return CLIResult(
            output=success_message,
            prev_exist=True,
            path=str(path),
            old_content=file_content,
            new_content=new_file_content,
        )

    def view(self, path: Path, view_range: list[int] | None = None) -> CLIResult:
        """
        View the contents of a file or a directory.
        """

        if view_range:
            logger.debug(f'the following view_range is passed with the view function--> type: {type(view_range)} | value: {view_range}')

            if isinstance(view_range, str):
                # Fixing the string to be a list
                view_range = ast.literal_eval(view_range)
                logger.debug(f'view_range converted the following list: {view_range}')
                if len(view_range) != 2 or not all(isinstance(i, int) for i in view_range):
                    logger.debug('Despite the modification, the view_range is invalid')
                else:
                    logger.debug('After the modification, the input is corrected the EditorToolParameterInvalidError exception will not happen')

            elif isinstance(view_range, list):
                logger.debug('The type of view_range is correctly provided as a list -- no modifications are needed')

                if len(view_range) != 2 or not all(isinstance(i, int) for i in view_range):
                    logger.debug('The view_range was a list but invalid')
                else:
                    logger.debug('The view_range was list and it was valid')

            else:
                logger.debug(f'view_range provided was {type(view_range)}\nThe type is invalid and cannot be fixed using the above fix')

        if path.is_dir():
            if view_range:
                raise EditorToolParameterInvalidError(
                    'view_range',
                    view_range,
                    'The `view_range` parameter is not allowed when `path` points to a directory.',
                )

            # First count hidden files/dirs in current directory only
            # -mindepth 1 excludes . and .. automatically
            _, hidden_stdout, _ = run_shell_cmd(
                rf"find -L {path} -mindepth 1 -maxdepth 1 -name '.*'"
            )
            hidden_count = (
                len(hidden_stdout.strip().split('\n')) if hidden_stdout.strip() else 0
            )

            # Then get files/dirs up to 2 levels deep, excluding hidden entries at both depth 1 and 2
            _, stdout, stderr = run_shell_cmd(
                rf"find -L {path} -maxdepth 2 -not \( -path '{path}/\.*' -o -path '{path}/*/\.*' \) | sort",
                truncate_notice=DIRECTORY_CONTENT_TRUNCATED_NOTICE,
            )
            if not stderr:
                # Add trailing slashes to directories
                paths = stdout.strip().split('\n') if stdout.strip() else []
                formatted_paths = []
                for p in paths:
                    if Path(p).is_dir():
                        formatted_paths.append(f'{p}/')
                    else:
                        formatted_paths.append(p)

                msg = [
                    f"Here's the files and directories up to 2 levels deep in {path}, excluding hidden items:\n"
                    + '\n'.join(formatted_paths)
                ]
                if hidden_count > 0:
                    msg.append(
                        f"\n{hidden_count} hidden files/directories in this directory are excluded. You can use 'ls -la {path}' to see them."
                    )
                stdout = '\n'.join(msg)
            return CLIResult(
                output=stdout,
                error=stderr,
                path=str(path),
                prev_exist=True,
            )

        # Validate file and count lines
        self.validate_file(path)

        # Handle supported binary files
        if self.is_supported_binary_file(path):
            file_content = self.read_file_markdown(path)
            return CLIResult(
                output=self._make_output(
                    file_content, str(path), 1, is_converted_markdown=True
                ),
                path=str(path),
                prev_exist=True,
            )

        num_lines = self._count_lines(path)

        start_line = 1
        if not view_range:
            file_content = self.read_file(path)
            output = self._make_output(file_content, str(path), start_line)

            return CLIResult(
                output=output,
                path=str(path),
                prev_exist=True,
            )

        if len(view_range) != 2 or not all(isinstance(i, int) for i in view_range):
            raise EditorToolParameterInvalidError(
                'view_range',
                view_range,
                'It should be a list of two integers.',
            )

        start_line, end_line = view_range
        if start_line < 1 or start_line > num_lines:
            raise EditorToolParameterInvalidError(
                'view_range',
                view_range,
                f'Its first element `{start_line}` should be within the range of lines of the file: {[1, num_lines]}.',
            )

        # Normalize end_line and provide a warning if it exceeds file length
        warning_message: str | None = None
        if end_line == -1:
            end_line = num_lines
        elif end_line > num_lines:
            warning_message = f"We only show up to {num_lines} since there're only {num_lines} lines in this file."
            end_line = num_lines

        if end_line < start_line:
            raise EditorToolParameterInvalidError(
                'view_range',
                view_range,
                f'Its second element `{end_line}` should be greater than or equal to the first element `{start_line}`.',
            )

        file_content = self.read_file(path, start_line=start_line, end_line=end_line)

        # Get the detected encoding
        output = self._make_output(
            '\n'.join(file_content.splitlines()), str(path), start_line
        )  # Remove extra newlines

        # Prepend warning if we truncated the end_line
        if warning_message:
            output = f'NOTE: {warning_message}\n{output}'

        return CLIResult(
            path=str(path),
            output=output,
            prev_exist=True,
        )

    @with_encoding
    def write_file(self, path: Path, file_text: str, encoding: str = 'utf-8') -> None:
        """
        Write the content of a file to a given path; raise a ToolError if an error occurs.

        Args:
            path: Path to the file to write
            file_text: Content to write to the file
            encoding: The encoding to use when writing the file (auto-detected by decorator)
        """
        self.validate_file(path)
        try:
            # Use open with encoding instead of path.write_text
            with open(path, 'w', encoding=encoding) as f:
                f.write(file_text)
        except Exception as e:
            raise ToolError(f'Ran into {e} while trying to write to {path}') from None

    @with_encoding
    def insert(
        self,
        path: Path,
        insert_line: int,
        new_str: str,
        enable_linting: bool,
        encoding: str = 'utf-8',
    ) -> CLIResult:
        """
        Implement the insert command, which inserts new_str at the specified line in the file content.

        Args:
            path: Path to the file
            insert_line: Line number where to insert the new content
            new_str: Content to insert
            enable_linting: Whether to run linting on the changes
            encoding: The encoding to use (auto-detected by decorator)
        """
        # Validate file and count lines
        self.validate_file(path)
        num_lines = self._count_lines(path)

        if insert_line < 0 or insert_line > num_lines:
            raise EditorToolParameterInvalidError(
                'insert_line',
                insert_line,
                f'It should be within the range of allowed values: {[0, num_lines]}',
            )

        new_str_lines = new_str.split('\n')

        # Create temporary file for the new content
        with tempfile.NamedTemporaryFile(
            mode='w', encoding=encoding, delete=False
        ) as temp_file:
            # Copy lines before insert point and save them for history
            history_lines = []
            with open(path, 'r', encoding=encoding) as f:
                for i, line in enumerate(f, 1):
                    if i > insert_line:
                        break
                    temp_file.write(line)
                    history_lines.append(line)

            # Insert new content
            for line in new_str_lines:
                temp_file.write(line + '\n')

            # Copy remaining lines and save them for history
            with open(path, 'r', encoding=encoding) as f:
                for i, line in enumerate(f, 1):
                    if i <= insert_line:
                        continue
                    temp_file.write(line)
                    history_lines.append(line)

        # Move temporary file to original location
        shutil.move(temp_file.name, path)

        # Read just the snippet range
        start_line = max(0, insert_line - SNIPPET_CONTEXT_WINDOW)
        end_line = min(
            num_lines + len(new_str_lines),
            insert_line + SNIPPET_CONTEXT_WINDOW + len(new_str_lines),
        )
        snippet = self.read_file(path, start_line=start_line + 1, end_line=end_line)

        # Save history - we already have the lines in memory
        file_text = ''.join(history_lines)
        self._history_manager.add_history(path, file_text)

        # Read new content for result
        new_file_text = self.read_file(path)

        success_message = f'The file {path} has been edited. '
        success_message += self._make_output(
            snippet,
            'a snippet of the edited file',
            max(1, insert_line - SNIPPET_CONTEXT_WINDOW + 1),
        )

        if enable_linting:
            # Run linting on the changes
            lint_results = self._run_linting(file_text, new_file_text, path)
            success_message += '\n' + lint_results + '\n'

        success_message += 'Review the changes and make sure they are as expected (correct indentation, no duplicate lines, etc). Edit the file again if necessary.'
        return CLIResult(
            output=success_message,
            prev_exist=True,
            path=str(path),
            old_content=file_text,
            new_content=new_file_text,
        )

    def validate_path(self, command: Command, path: Path) -> None:
        """
        Check that the path/command combination is valid.

        Validates:
        1. Path is absolute
        2. Path and command are compatible
        """
        # Check if its an absolute path
        if not path.is_absolute():
            suggestion_message = (
                'The path should be an absolute path, starting with `/`.'
            )

            # Only suggest the absolute path if cwd is provided and the path exists
            if self._cwd is not None:
                suggested_path = self._cwd / path
                if suggested_path.exists():
                    suggestion_message += f' Maybe you meant {suggested_path}?'

            raise EditorToolParameterInvalidError(
                'path',
                path,
                suggestion_message,
            )

        # Check if path and command are compatible
        if command == 'create' and path.exists():
            raise EditorToolParameterInvalidError(
                'path',
                path,
                f'File already exists at: {path}. Cannot overwrite files using command `create`.',
            )
        if command != 'create' and not path.exists():
            raise EditorToolParameterInvalidError(
                'path',
                path,
                f'The path {path} does not exist. Please provide a valid path.',
            )
        if command != 'view':
            if path.is_dir():
                raise EditorToolParameterInvalidError(
                    'path',
                    path,
                    f'The path {path} is a directory and only the `view` command can be used on directories.',
                )

            if self.is_supported_binary_file(path):
                raise EditorToolParameterInvalidError(
                    'path',
                    path,
                    f'The path {path} points to a binary file ({path.suffix}) and only the `view` command can be used on supported binary files.',
                )

    def undo_edit(self, path: Path) -> CLIResult:
        """
        Implement the undo_edit command.
        """
        current_text = self.read_file(path)
        old_text = self._history_manager.pop_last_history(path)
        if old_text is None:
            raise ToolError(f'No edit history found for {path}.')

        self.write_file(path, old_text)

        return CLIResult(
            output=f'Last edit to {path} undone successfully. {self._make_output(old_text, str(path))}',
            path=str(path),
            prev_exist=True,
            old_content=current_text,
            new_content=old_text,
        )

    def validate_file(self, path: Path) -> None:
        """
        Validate a file for reading or editing operations.

        Args:
            path: Path to the file to validate

        Raises:
            FileValidationError: If the file fails validation
        """
        # Skip validation for directories or non-existent files (for create command)
        if not path.exists() or not path.is_file():
            return

        # Check file size
        file_size = os.path.getsize(path)
        max_size = self._max_file_size
        if file_size > max_size:
            raise FileValidationError(
                path=str(path),
                reason=f'File is too large ({file_size / 1024 / 1024:.1f}MB). Maximum allowed size is {int(max_size / 1024 / 1024)}MB.',
            )

        # Skip supported binary formats
        if self.is_supported_binary_file(path):
            return

        # Check file type
        if is_binary(str(path)):
            raise FileValidationError(
                path=str(path),
                reason='File appears to be binary and this file type cannot be read or edited by this tool.',
            )

    @with_encoding
    def read_file(
        self,
        path: Path,
        start_line: int | None = None,
        end_line: int | None = None,
        encoding: str = 'utf-8',  # Default will be overridden by decorator
    ) -> str:
        """
        Read the content of a file from a given path; raise a ToolError if an error occurs.

        Args:
            path: Path to the file to read
            start_line: Optional start line number (1-based). If provided with end_line, only reads that range.
            end_line: Optional end line number (1-based). Must be provided with start_line.
            encoding: The encoding to use when reading the file (auto-detected by decorator)
        """
        self.validate_file(path)
        try:
            if start_line is not None and end_line is not None:
                # Read only the specified line range
                lines = []
                with open(path, 'r', encoding=encoding) as f:
                    for i, line in enumerate(f, 1):
                        if i > end_line:
                            break
                        if i >= start_line:
                            lines.append(line)
                return ''.join(lines)
            elif start_line is not None or end_line is not None:
                raise ValueError(
                    'Both start_line and end_line must be provided together'
                )
            else:
                # Use line-by-line reading to avoid loading entire file into memory
                with open(path, 'r', encoding=encoding) as f:
                    return ''.join(f)
        except Exception as e:
            raise ToolError(f'Ran into {e} while trying to read {path}') from None

    def read_file_markdown(self, path: Path) -> str:
        try:
            result = self._markdown_converter.convert(str(path))
            return result.text_content
        except Exception as e:
            raise ToolError(
                f'Error in converting file to Markdown: {str(e)}. Please use Python code to read {path}'
            ) from None

    def is_supported_binary_file(self, path: Path) -> bool:
        return path.suffix.lower() in self.SUPPORTED_BINARY_EXTENSIONS

    def _make_output(
        self,
        snippet_content: str,
        snippet_description: str,
        start_line: int = 1,
        is_converted_markdown: bool = False,
    ) -> str:
        """
        Generate output for the CLI based on the content of a code snippet.
        """
        # If the content is converted from Markdown, we don't need line numbers
        if is_converted_markdown:
            snippet_content = maybe_truncate(
                snippet_content, truncate_notice=BINARY_FILE_CONTENT_TRUNCATED_NOTICE
            )
            return (
                f"Here's the content of the file {snippet_description} displayed in Markdown format:\n"
                + snippet_content
                + '\n'
            )

        snippet_content = maybe_truncate(
            snippet_content, truncate_notice=TEXT_FILE_CONTENT_TRUNCATED_NOTICE
        )

        snippet_content = '\n'.join(
            [
                f'{i + start_line:6}\t{line}'
                for i, line in enumerate(snippet_content.split('\n'))
            ]
        )
        return (
            f"Here's the result of running `cat -n` on {snippet_description}:\n"
            + snippet_content
            + '\n'
        )

    def _run_linting(self, old_content: str, new_content: str, path: Path) -> str:
        """
        Run linting on file changes and return formatted results.
        """
        # Create a temporary directory
        with tempfile.TemporaryDirectory() as temp_dir:
            # Create paths with exact filenames in temp directory
            temp_old = Path(temp_dir) / f'old.{path.name}'
            temp_new = Path(temp_dir) / f'new.{path.name}'

            # Write content to temporary files
            temp_old.write_text(old_content)
            temp_new.write_text(new_content)

            # Run linting on the changes
            results = self._linter.lint_file_diff(str(temp_old), str(temp_new))

            if not results:
                return 'No linting issues found in the changes.'

            # Format results
            output = ['Linting issues found in the changes:']
            for result in results:
                output.append(
                    f'- Line {result.line}, Column {result.column}: {result.message}'
                )
            return '\n'.join(output) + '\n'

    def _find_all_occurrences(self, old_str: str, file_content: str) -> list[tuple[int, str, int]]:
        """
        Find all occurrences using regex
        Escape special regex characters in old_str to match it literally
        """
        pattern = re.escape(old_str)
        occurrences = [
            (
                file_content.count('\n', 0, match.start()) + 1,  # line number
                match.group(),  # matched text
                match.start(),  # start position
            )
            for match in re.finditer(pattern, file_content)
        ]

        return occurrences

    def _align_new_str(self, file_content: str, occurrence: tuple[int, str, int], new_str: str) -> str:
        """
        Align the indentation of new_str to match the occurrence in file_content.
        """
        def count_line_indent(line):
            return len(line) - len(line.lstrip())
        if occurrence.range().end.line - occurrence.range().start.line == 0:
            return new_str
        first_line = file_content.splitlines()[occurrence.range().start.line]
        first_line_indent = count_line_indent(first_line)

        new_str_lines = new_str.splitlines()
        other_lines_indent = count_line_indent(new_str_lines[1])
        other_lines_shift = first_line_indent - other_lines_indent + (4 if new_str_lines[0][-1].rstrip() == ":" else 0)  # TODO: this can be a more accurate check

        # shifting lines after the first line - shift value could be negative
        if other_lines_shift >= 0:
            aligned_new_str_lines = [new_str_lines[0]] + [(" " * other_lines_shift) + line for line in new_str_lines[1:]]
        else:
            # check not to remove non-whitespace chars
            aligned_new_str_lines = [new_str_lines[0]] + [line[min(abs(other_lines_shift), count_line_indent(line)):] for line in new_str_lines[1:]]
        return "\n".join(aligned_new_str_lines)

    def _replace_and_check_syntax(self, file_content: str, matched_text: str, new_str: str, idx: int, path: Path) -> tuple[str, SyntaxError | None]:
        """
        Replace matched_text with new_str at index idx in file_content,
        and check for syntax errors if the file is a Python file.
        """
        new_file_content = (
            file_content[:idx] + new_str + file_content[idx + len(matched_text):]
        )

        syntax_error = None
        if path.suffix == '.py':
            try:
                compile(new_file_content, str(path), 'exec')
            except SyntaxError as e:
                syntax_error = e

        return new_file_content, syntax_error

    def _find_occurrences_with_ignorance(
            self,
            file_content: str,
            old_str: str,
            ignorance_patterns: list[str],
            old_str_transform: Callable[[str], str] | None = None,
        ) -> list[tuple[int, str, int]]:
        """
        Find all occurrences of old_str in file_content while ignoring specified patterns.
        """
        # Create a combined regex pattern to ignore specified patterns
        combined_pattern = "|".join(ignorance_patterns)

        # create a list of all matches range [(a,b), (c,d), ...] in file_content
        ignore_ranges = [
            (match.start(), match.end())
            for match in re.finditer(combined_pattern, file_content, re.MULTILINE)
        ]

        # remove all occurrences of combined_pattern in old_str and file_content
        old_str = re.sub(combined_pattern, '', old_str, flags=re.MULTILINE)
        if old_str_transform:
            old_str = old_str_transform(old_str)
        if not len(old_str):  # if the old_str becomes empty after ignoring all the patterns
            return []

        file_content_ignored = re.sub(combined_pattern, '', file_content, flags=re.MULTILINE)

        # find occurrences of old_str in file_content_ignored, and return the match ranges in the original non-ignored file_content
        occurrences = []
        for match in re.finditer(re.escape(old_str), file_content_ignored):
            start = match.start()
            end = match.end()
            # map the start and end positions back to the original file_content
            for ignore_start, ignore_end in ignore_ranges:
                if ignore_start < start:
                    start += ignore_end - ignore_start
                    end += ignore_end - ignore_start
                elif ignore_start >= start and ignore_start < end:
                    end += ignore_end - ignore_start
                else:
                    break
                
            occurrences.append((
                file_content.count('\n', 0, start) + 1,  # line number
                file_content[start:end],  # matched text
                start,  # start position
            ))

        return occurrences
    
    def _shift_indent(self, code: str, shift_width: int) -> str:
        """
        Shift the indentation of the given code by shift_width spaces.
        Positive shift_width increases indentation, negative decreases it.
        """
        shifted_lines = []
        for line in code.splitlines():
            if line.strip() == '':
                # Keep empty lines unchanged
                shifted_lines.append(line)
                continue
            current_indent = len(line) - len(line.lstrip())
            new_indent = max(0, current_indent + shift_width)
            shifted_line = ' ' * new_indent + line.lstrip()
            shifted_lines.append(shifted_line)
        return '\n'.join(shifted_lines)
