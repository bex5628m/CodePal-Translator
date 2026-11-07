"""
Comprehensive Bidirectional Translation Test Suite for Python <-> Java.
Includes test cases across arithmetic, strings, collections, loops, recursion,
OOP, inheritance, exceptions, file I/O, edge cases, and semantic boundaries.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal


@dataclass(frozen=True)
class LanguageBoundaryNote:
    feature: str
    python_behavior: str
    java_behavior: str
    adaptation_strategy: str


# Honest documentation of unsupported language features and language boundaries
LANGUAGE_BOUNDARIES: list[LanguageBoundaryNote] = [
    LanguageBoundaryNote(
        feature="Arbitrary-Precision Integers",
        python_behavior="Python 'int' has unbounded precision and never overflows.",
        java_behavior="Java primitive 'int' is 32-bit (max 2,147,483,647); 'long' is 64-bit (max ~9.22e18). Exceeding long requires java.math.BigInteger.",
        adaptation_strategy="Use 'long' for sums/products where overflow risk exists; use BigInteger for unbounded math.",
    ),
    LanguageBoundaryNote(
        feature="Floor Division vs Truncating Integer Division",
        python_behavior="-7 // 2 yields -4 (floors toward negative infinity).",
        java_behavior="-7 / 2 yields -3 (truncates toward zero). Math.floorDiv(-7, 2) is needed to match Python.",
        adaptation_strategy="Use Math.floorDiv(a, b) in Java when negative operands are possible.",
    ),
    LanguageBoundaryNote(
        feature="Negative Indexing & Slicing",
        python_behavior="s[-1] accesses the last element; s[1:4] extracts a slice.",
        java_behavior="Java arrays and strings do not support negative indexing (throws IndexOutOfBoundsException).",
        adaptation_strategy="Translate to s.charAt(s.length() - 1) or arr[arr.length - 1] and s.substring(1, 4).",
    ),
    LanguageBoundaryNote(
        feature="Object Reference vs Value Equality",
        python_behavior="'==' calls __eq__ (deep/value equality); 'is' checks identity.",
        java_behavior="'==' on objects checks reference identity; '.equals()' checks semantic value equality.",
        adaptation_strategy="Translate Python '==' on strings and objects to .equals() in Java.",
    ),
    LanguageBoundaryNote(
        feature="Truthiness / Falsy Evaluation",
        python_behavior="Empty collections ([], {}, '') and 0 evaluate to False in boolean contexts.",
        java_behavior="Java requires explicit boolean expressions; objects/collections do not coerce to boolean.",
        adaptation_strategy="Translate 'if not arr:' to 'if (arr == null || arr.isEmpty())'.",
    ),
    LanguageBoundaryNote(
        feature="Multiple Inheritance",
        python_behavior="Python supports multiple class inheritance (class C(A, B)) with C3 MRO.",
        java_behavior="Java supports single class inheritance only; multiple interfaces with default methods.",
        adaptation_strategy="Translate secondary base classes to Java interfaces or use composition.",
    ),
    LanguageBoundaryNote(
        feature="Generators & Yield",
        python_behavior="'yield' produces stateful generator coroutines.",
        java_behavior="Java has no native 'yield' keyword for coroutines (requires custom Iterator or Stream).",
        adaptation_strategy="Translate to in-memory List collection return or implement Iterator<T>.",
    ),
    LanguageBoundaryNote(
        feature="Dynamic Monkey-Patching & eval()",
        python_behavior="Attributes and methods can be attached dynamically at runtime; eval() executes code.",
        java_behavior="Java is statically compiled and typed; dynamic mutation is impossible without reflection.",
        adaptation_strategy="Unsupported language feature. Must be explicitly flagged as untranslatable.",
    ),
]


@dataclass
class TestCase:
    id: str
    category: str
    description: str
    python_code: str
    expected_java_signature: str
    expected_java_snippet: str
    java_code: str
    expected_python_snippet: str
    edge_cases: list[str] = field(default_factory=list)
    boundary_notes: str | None = None


COMPREHENSIVE_CASES: list[TestCase] = [
    TestCase(
        id="arithmetic_basic",
        category="Arithmetic",
        description="Basic arithmetic operations with order of operations",
        python_code="def compute_expression(a: int, b: int, c: int) -> int:\n    return (a + b) * c - (a // b)",
        expected_java_signature="int computeExpression(int a, int b, int c)",
        expected_java_snippet="return (a + b) * c - (a / b);",
        java_code="public class Solution {\n    public static int computeExpression(int a, int b, int c) {\n        return (a + b) * c - (a / b);\n    }\n}",
        expected_python_snippet="return (a + b) * c - (a // b)",
        edge_cases=["Division by zero", "Negative numbers", "Operator precedence"],
    ),
    TestCase(
        id="arithmetic_float_volume",
        category="Arithmetic & Floating Point",
        description="Volume calculation requiring true floating-point division",
        python_code="def find_volume(l: float, b: float, h: float) -> float:\n    return (l * b * h) / 2.0",
        expected_java_signature="double findVolume(double l, double b, double h)",
        expected_java_snippet="return (l * b * h) / 2.0;",
        java_code="public class Solution {\n    public static double findVolume(double l, double b, double h) {\n        return (l * b * h) / 2.0;\n    }\n}",
        expected_python_snippet="return (l * b * h) / 2.0",
        edge_cases=["Odd products (1, 1, 1) -> 0.5", "Large coordinates", "Zero volume"],
    ),
    TestCase(
        id="strings_palindrome",
        category="Strings",
        description="String palindrome check with two pointers",
        python_code=(
            "def is_palindrome(s: str) -> bool:\n"
            "    left = 0\n"
            "    right = len(s) - 1\n"
            "    while left < right:\n"
            "        if s[left] != s[right]:\n"
            "            return False\n"
            "        left += 1\n"
            "        right -= 1\n"
            "    return True"
        ),
        expected_java_signature="boolean isPalindrome(String s)",
        expected_java_snippet="s.charAt(left) != s.charAt(right)",
        java_code=(
            "public class Solution {\n"
            "    public static boolean isPalindrome(String s) {\n"
            "        if (s == null) return false;\n"
            "        int left = 0, right = s.length() - 1;\n"
            "        while (left < right) {\n"
            "            if (s.charAt(left) != s.charAt(right)) return false;\n"
            "            left++;\n"
            "            right--;\n"
            "        }\n"
            "        return true;\n"
            "    }\n"
            "}"
        ),
        expected_python_snippet="while left < right:",
        edge_cases=["Empty string", "Single char", "Even length", "Odd length"],
    ),
    TestCase(
        id="arrays_binary_search",
        category="Arrays & Searching",
        description="Iterative binary search over sorted integer array",
        python_code=(
            "def binary_search(arr: list[int], target: int) -> int:\n"
            "    low = 0\n"
            "    high = len(arr) - 1\n"
            "    while low <= high:\n"
            "        mid = (low + high) // 2\n"
            "        if arr[mid] == target:\n"
            "            return mid\n"
            "        elif arr[mid] < target:\n"
            "            low = mid + 1\n"
            "        else:\n"
            "            high = mid - 1\n"
            "    return -1"
        ),
        expected_java_signature="int binarySearch(int[] arr, int target)",
        expected_java_snippet="int mid = (low + high) / 2;",
        java_code=(
            "public class Solution {\n"
            "    public static int binarySearch(int[] arr, int target) {\n"
            "        if (arr == null) return -1;\n"
            "        int low = 0, high = arr.length - 1;\n"
            "        while (low <= high) {\n"
            "            int mid = (low + high) / 2;\n"
            "            if (arr[mid] == target) return mid;\n"
            "            else if (arr[mid] < target) low = mid + 1;\n"
            "            else high = mid - 1;\n"
            "        }\n"
            "        return -1;\n"
            "    }\n"
            "}"
        ),
        expected_python_snippet="while low <= high:",
        edge_cases=["Empty array", "Target at first index", "Target at last index", "Target missing"],
    ),
    TestCase(
        id="collections_dict_freq",
        category="Dictionaries & Maps",
        description="Count frequency of words using dictionary / HashMap",
        python_code=(
            "def word_frequencies(words: list[str]) -> dict[str, int]:\n"
            "    freq = {}\n"
            "    for w in words:\n"
            "        freq[w] = freq.get(w, 0) + 1\n"
            "    return freq"
        ),
        expected_java_signature="Map<String, Integer> wordFrequencies(List<String> words)",
        expected_java_snippet="Map<String, Integer>",
        java_code=(
            "import java.util.*;\n\n"
            "public class Solution {\n"
            "    public static Map<String, Integer> wordFrequencies(List<String> words) {\n"
            "        Map<String, Integer> freq = new HashMap<>();\n"
            "        if (words == null) return freq;\n"
            "        for (String w : words) {\n"
            "            freq.put(w, freq.getOrDefault(w, 0) + 1);\n"
            "        }\n"
            "        return freq;\n"
            "    }\n"
            "}"
        ),
        expected_python_snippet="freq.get(w, 0) + 1",
        edge_cases=["Empty list", "Duplicate words", "Case sensitivity"],
    ),
    TestCase(
        id="recursion_fibonacci",
        category="Recursion",
        description="Recursive Fibonacci with base cases",
        python_code=(
            "def fibonacci(n: int) -> int:\n"
            "    if n <= 0:\n"
            "        return 0\n"
            "    elif n == 1:\n"
            "        return 1\n"
            "    return fibonacci(n - 1) + fibonacci(n - 2)"
        ),
        expected_java_signature="int fibonacci(int n)",
        expected_java_snippet="return fibonacci(n - 1) + fibonacci(n - 2);",
        java_code=(
            "public class Solution {\n"
            "    public static int fibonacci(int n) {\n"
            "        if (n <= 0) return 0;\n"
            "        if (n == 1) return 1;\n"
            "        return fibonacci(n - 1) + fibonacci(n - 2);\n"
            "    }\n"
            "}"
        ),
        expected_python_snippet="return fibonacci(n - 1) + fibonacci(n - 2)",
        edge_cases=["n = 0", "n = 1", "Negative n", "Stack overflow on large n"],
    ),
    TestCase(
        id="oop_counter_encapsulation",
        category="OOP & Classes",
        description="Class with private state, constructor, and mutation methods",
        python_code=(
            "class BankAccount:\n"
            "    def __init__(self, account_id: str, balance: float):\n"
            "        self._account_id = account_id\n"
            "        self._balance = balance\n"
            "    def deposit(self, amount: float) -> bool:\n"
            "        if amount <= 0:\n"
            "            return False\n"
            "        self._balance += amount\n"
            "        return True\n"
            "    def get_balance(self) -> float:\n"
            "        return self._balance"
        ),
        expected_java_signature="public class BankAccount",
        expected_java_snippet="private double balance;",
        java_code=(
            "public class BankAccount {\n"
            "    private String accountId;\n"
            "    private double balance;\n"
            "    public BankAccount(String accountId, double balance) {\n"
            "        this.accountId = accountId;\n"
            "        this.balance = balance;\n"
            "    }\n"
            "    public boolean deposit(double amount) {\n"
            "        if (amount <= 0) return false;\n"
            "        this.balance += amount;\n"
            "        return true;\n"
            "    }\n"
            "    public double getBalance() {\n"
            "        return this.balance;\n"
            "    }\n"
            "}"
        ),
        expected_python_snippet="def deposit(self, amount",
        edge_cases=["Negative deposit", "Zero deposit", "Initial zero balance"],
    ),
    TestCase(
        id="inheritance_shapes",
        category="Inheritance & Polymorphism",
        description="Subclass extending a base class and overriding method",
        python_code=(
            "class Shape:\n"
            "    def __init__(self, name: str):\n"
            "        self.name = name\n"
            "    def area(self) -> float:\n"
            "        return 0.0\n\n"
            "class Circle(Shape):\n"
            "    def __init__(self, radius: float):\n"
            "        super().__init__('Circle')\n"
            "        self.radius = radius\n"
            "    def area(self) -> float:\n"
            "        return 3.14159 * self.radius * self.radius"
        ),
        expected_java_signature="public class Circle extends Shape",
        expected_java_snippet="super(\"Circle\");",
        java_code=(
            "class Shape {\n"
            "    protected String name;\n"
            "    public Shape(String name) {\n"
            "        this.name = name;\n"
            "    }\n"
            "    public double area() {\n"
            "        return 0.0;\n"
            "    }\n"
            "}\n\n"
            "public class Circle extends Shape {\n"
            "    private double radius;\n"
            "    public Circle(double radius) {\n"
            "        super(\"Circle\");\n"
            "        this.radius = radius;\n"
            "    }\n"
            "    @Override\n"
            "    public double area() {\n"
            "        return 3.14159 * radius * radius;\n"
            "    }\n"
            "}"
        ),
        expected_python_snippet="super().__init__",
        edge_cases=["Radius 0.0", "Negative radius", "Polymorphic dispatch"],
    ),
    TestCase(
        id="exceptions_safe_parse",
        category="Exception Handling",
        description="Try-catch block handling numeric parse errors",
        python_code=(
            "def safe_parse_int(text: str, default_val: int) -> int:\n"
            "    try:\n"
            "        return int(text)\n"
            "    except (ValueError, TypeError):\n"
            "        return default_val"
        ),
        expected_java_signature="int safeParseInt(String text, int defaultVal)",
        expected_java_snippet="catch (NumberFormatException",
        java_code=(
            "public class Solution {\n"
            "    public static int safeParseInt(String text, int defaultVal) {\n"
            "        if (text == null) return defaultVal;\n"
            "        try {\n"
            "            return Integer.parseInt(text.trim());\n"
            "        } catch (NumberFormatException e) {\n"
            "            return defaultVal;\n"
            "        }\n"
            "    }\n"
            "}"
        ),
        expected_python_snippet="except (ValueError, TypeError):",
        edge_cases=["Non-numeric string", "Null/None input", "Valid negative string", "Empty string"],
    ),
    TestCase(
        id="file_io_lines",
        category="File Handling Semantics",
        description="Reading lines from a file using context manager / try-with-resources",
        python_code=(
            "def count_file_lines(filepath: str) -> int:\n"
            "    try:\n"
            "        with open(filepath, 'r', encoding='utf-8') as fh:\n"
            "            return sum(1 for _ in fh)\n"
            "    except OSError:\n"
            "        return -1"
        ),
        expected_java_signature="int countFileLines(String filepath)",
        expected_java_snippet="try (BufferedReader",
        java_code=(
            "import java.io.*;\n\n"
            "public class Solution {\n"
            "    public static int countFileLines(String filepath) {\n"
            "        if (filepath == null) return -1;\n"
            "        try (BufferedReader reader = new BufferedReader(new FileReader(filepath))) {\n"
            "            int count = 0;\n"
            "            while (reader.readLine() != null) {\n"
            "                count++;\n"
            "            }\n"
            "            return count;\n"
            "        } catch (IOException e) {\n"
            "            return -1;\n"
            "        }\n"
            "    }\n"
            "}"
        ),
        expected_python_snippet="with open(filepath",
        edge_cases=["Non-existent file", "Empty file", "Permission denied"],
    ),
    TestCase(
        id="matrix_sort_stability",
        category="Matrix & Stability",
        description="Sort 2D matrix rows by row sum with 64-bit accumulator and stability",
        python_code=(
            "def sort_matrix(M: list[list[int]]) -> list[list[int]]:\n"
            "    return sorted(M, key=sum)"
        ),
        expected_java_signature="List<List<Integer>> sortMatrix(List<List<Integer>> m)",
        expected_java_snippet="Long.compare",
        java_code=(
            "import java.util.*;\n\n"
            "public class Solution {\n"
            "    private static long sumRow(List<Integer> row) {\n"
            "        if (row == null) return 0L;\n"
            "        long total = 0L;\n"
            "        for (Integer val : row) {\n"
            "            if (val != null) total += val.longValue();\n"
            "        }\n"
            "        return total;\n"
            "    }\n"
            "    public static List<List<Integer>> sortMatrix(List<List<Integer>> m) {\n"
            "        if (m == null) return null;\n"
            "        List<List<Integer>> res = new ArrayList<>(m);\n"
            "        res.sort((r1, r2) -> Long.compare(sumRow(r1), sumRow(r2)));\n"
            "        return res;\n"
            "    }\n"
            "}"
        ),
        expected_python_snippet="sorted(M, key=sum)",
        edge_cases=["Ragged rows", "Negative values", "Integer overflow", "Equal-sum stability"],
    ),
]

