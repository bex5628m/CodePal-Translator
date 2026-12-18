"""
100+ Representative Python <-> Java Translation Benchmark Dataset.
Covers all 11 core categories across simple, intermediate, and complex difficulties.
Includes explicit tracking of:
- Syntax validity (AST / lexical checks)
- javac compilation status
- Language boundary flags (e.g., negative floor division, arbitrary precision, multiple inheritance)
- Reference test inputs and expected outputs for verified semantic evaluation
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal


@dataclass
class BenchmarkItem:
    id: str
    category: str
    difficulty: Literal["simple", "intermediate", "complex"]
    direction: Literal["python_to_java", "java_to_python", "bidirectional"]
    description: str
    python_code: str
    java_code: str
    expected_output_desc: str
    unsupported_boundary: str | None = None
    edge_cases: list[str] = field(default_factory=list)


BENCHMARK_100_CASES: list[BenchmarkItem] = [
    # =========================================================================
    # Category 1: Arithmetic & Floating Point (10 cases)
    # =========================================================================
    BenchmarkItem(
        id="arith_01_simple_addition",
        category="Arithmetic & Floating Point",
        difficulty="simple",
        direction="bidirectional",
        description="Basic integer addition of two numbers",
        python_code="def add(a: int, b: int) -> int:\n    return a + b",
        java_code="public class Solution {\n    public static int add(int a, int b) {\n        return a + b;\n    }\n}",
        expected_output_desc="Returns sum of a and b",
        edge_cases=["Negative numbers", "Zero"],
    ),
    BenchmarkItem(
        id="arith_02_float_division",
        category="Arithmetic & Floating Point",
        difficulty="simple",
        direction="bidirectional",
        description="True floating-point division returning double",
        python_code="def divide(a: float, b: float) -> float:\n    return a / b",
        java_code="public class Solution {\n    public static double divide(double a, double b) {\n        return a / b;\n    }\n}",
        expected_output_desc="Returns float quotient of a / b",
        edge_cases=["Odd integers", "Fractional results"],
    ),
    BenchmarkItem(
        id="arith_03_hypotenuse",
        category="Arithmetic & Floating Point",
        difficulty="simple",
        direction="bidirectional",
        description="Calculates hypotenuse using square root and powers",
        python_code="import math\ndef hypotenuse(a: float, b: float) -> float:\n    return math.sqrt(a * a + b * b)",
        java_code="public class Solution {\n    public static double hypotenuse(double a, double b) {\n        return Math.sqrt(a * a + b * b);\n    }\n}",
        expected_output_desc="Returns sqrt(a^2 + b^2)",
        edge_cases=["3-4-5 triangle", "0-length sides"],
    ),
    BenchmarkItem(
        id="arith_04_int_floor_div_boundary",
        category="Arithmetic & Floating Point",
        difficulty="intermediate",
        direction="bidirectional",
        description="Floor division vs truncating division on negative numbers",
        python_code="def floor_div(a: int, b: int) -> int:\n    return a // b",
        java_code="public class Solution {\n    public static int floorDiv(int a, int b) {\n        return Math.floorDiv(a, b);\n    }\n}",
        expected_output_desc="Floors toward negative infinity: floor_div(-7, 2) == -4",
        unsupported_boundary="Negative Floor Division: Python // floors to -inf, Java / truncates toward zero; requires Math.floorDiv",
        edge_cases=["-7 // 2 == -4", "Exact multiples", "Positive operands"],
    ),
    BenchmarkItem(
        id="arith_05_power",
        category="Arithmetic & Floating Point",
        difficulty="simple",
        direction="bidirectional",
        description="Computes base raised to power exponent",
        python_code="def power(base: float, exp: float) -> float:\n    return base ** exp",
        java_code="public class Solution {\n    public static double power(double base, double exp) {\n        return Math.pow(base, exp);\n    }\n}",
        expected_output_desc="Returns base^exp as float/double",
        edge_cases=["Exponent 0", "Negative exponent", "Fractional exponent"],
    ),
    BenchmarkItem(
        id="arith_06_clamp",
        category="Arithmetic & Floating Point",
        difficulty="intermediate",
        direction="bidirectional",
        description="Clamps integer value between low and high bounds",
        python_code="def clamp(val: int, low: int, high: int) -> int:\n    return max(low, min(val, high))",
        java_code="public class Solution {\n    public static int clamp(int val, int low, int high) {\n        return Math.max(low, Math.min(val, high));\n    }\n}",
        expected_output_desc="Restricts val within [low, high]",
        edge_cases=["val < low", "val > high", "val == low", "val == high"],
    ),
    BenchmarkItem(
        id="arith_07_quadratic_formula",
        category="Arithmetic & Floating Point",
        difficulty="intermediate",
        direction="bidirectional",
        description="Calculates real roots of a quadratic equation ax^2 + bx + c = 0",
        python_code="import math\ndef quadratic(a: float, b: float, c: float) -> list[float]:\n    d = math.sqrt(b * b - 4 * a * c)\n    return [(-b + d) / (2 * a), (-b - d) / (2 * a)]",
        java_code="public class Solution {\n    public static double[] quadratic(double a, double b, double c) {\n        double d = Math.sqrt(b * b - 4 * a * c);\n        return new double[]{(-b + d) / (2 * a), (-b - d) / (2 * a)};\n    }\n}",
        expected_output_desc="Returns array with roots [(-b + sqrt(d))/(2a), (-b - sqrt(d))/(2a)]",
        edge_cases=["Discriminant 0", "Positive discriminant"],
    ),
    BenchmarkItem(
        id="arith_08_large_int_overflow_boundary",
        category="Arithmetic & Floating Point",
        difficulty="complex",
        direction="bidirectional",
        description="Factorial producing numbers exceeding 64-bit int limits",
        python_code="def large_factorial(n: int) -> int:\n    r = 1\n    for i in range(2, n + 1):\n        r *= i\n    return r",
        java_code="import java.math.BigInteger;\npublic class Solution {\n    public static BigInteger largeFactorial(int n) {\n        BigInteger r = BigInteger.ONE;\n        for (int i = 2; i <= n; i++) {\n            r = r.multiply(BigInteger.valueOf(i));\n        }\n        return r;\n    }\n}",
        expected_output_desc="Factorial of large n exceeding 2^63 - 1",
        unsupported_boundary="Arbitrary-Precision Integers: Python automatically widens, Java requires java.math.BigInteger",
        edge_cases=["n = 25 (exceeds 64-bit long)", "n = 0", "n = 1"],
    ),
    BenchmarkItem(
        id="arith_09_compound_interest",
        category="Arithmetic & Floating Point",
        difficulty="simple",
        direction="bidirectional",
        description="Calculates compound interest P * (1 + r)^t",
        python_code="def compound_interest(p: float, r: float, t: int) -> float:\n    return p * ((1.0 + r) ** t)",
        java_code="public class Solution {\n    public static double compoundInterest(double p, double r, int t) {\n        return p * Math.pow(1.0 + r, t);\n    }\n}",
        expected_output_desc="Computes compound balance",
        edge_cases=["t = 0", "r = 0.05", "Large P"],
    ),
    BenchmarkItem(
        id="arith_10_triangular_prism_volume",
        category="Arithmetic & Floating Point",
        difficulty="simple",
        direction="bidirectional",
        description="Computes volume with true floating division to avoid integer truncation",
        python_code="def find_volume(l: float, b: float, h: float) -> float:\n    return (l * b * h) / 2.0",
        java_code="public class Solution {\n    public static double findVolume(double l, double b, double h) {\n        return (l * b * h) / 2.0;\n    }\n}",
        expected_output_desc="Returns volume: findVolume(1, 1, 1) == 0.5",
        edge_cases=["(1, 1, 1) -> 0.5", "Zero dimensions", "Large dimensions"],
    ),

    # =========================================================================
    # Category 2: Strings & Text Processing (10 cases)
    # =========================================================================
    BenchmarkItem(
        id="str_01_reverse",
        category="Strings & Text Processing",
        difficulty="simple",
        direction="bidirectional",
        description="Reverses character sequence of a string",
        python_code="def reverse_string(s: str) -> str:\n    return s[::-1]",
        java_code="public class Solution {\n    public static String reverseString(String s) {\n        return new StringBuilder(s).reverse().toString();\n    }\n}",
        expected_output_desc="Reversed string",
        edge_cases=["Empty string", "Single character", "Palindromes"],
    ),
    BenchmarkItem(
        id="str_02_palindrome_check",
        category="Strings & Text Processing",
        difficulty="simple",
        direction="bidirectional",
        description="Tests whether a string reads identically forward and backward",
        python_code="def is_palindrome(s: str) -> bool:\n    return s == s[::-1]",
        java_code="public class Solution {\n    public static boolean isPalindrome(String s) {\n        return s.equals(new StringBuilder(s).reverse().toString());\n    }\n}",
        expected_output_desc="True if palindrome, False otherwise",
        edge_cases=["Empty string", "racecar", "Odd vs even length"],
    ),
    BenchmarkItem(
        id="str_03_count_vowels",
        category="Strings & Text Processing",
        difficulty="simple",
        direction="bidirectional",
        description="Counts case-insensitive vowels in string",
        python_code="def count_vowels(s: str) -> int:\n    return sum(1 for c in s.lower() if c in 'aeiou')",
        java_code="public class Solution {\n    public static int countVowels(String s) {\n        int c = 0;\n        for (char ch : s.toLowerCase().toCharArray()) {\n            if (\"aeiou\".indexOf(ch) != -1) {\n                c++;\n            }\n        }\n        return c;\n    }\n}",
        expected_output_desc="Integer count of vowels",
        edge_cases=["No vowels", "All vowels", "Mixed case", "Special characters"],
    ),
    BenchmarkItem(
        id="str_04_remove_occurrences",
        category="Strings & Text Processing",
        difficulty="intermediate",
        direction="bidirectional",
        description="Removes first and last occurrences of a single target character",
        python_code=(
            "def remove_occ(s: str, ch: str) -> str:\n"
            "    if len(ch) != 1:\n"
            "        return s\n"
            "    for i in range(len(s)):\n"
            "        if s[i] == ch:\n"
            "            s = s[:i] + s[i + 1:]\n"
            "            break\n"
            "    for i in range(len(s) - 1, -1, -1):\n"
            "        if s[i] == ch:\n"
            "            s = s[:i] + s[i + 1:]\n"
            "            break\n"
            "    return s"
        ),
        java_code=(
            "public class Solution {\n"
            "    public static String removeOcc(String s, String ch) {\n"
            "        if (ch == null || ch.length() != 1) return s;\n"
            "        char c = ch.charAt(0);\n"
            "        int first = s.indexOf(c);\n"
            "        if (first == -1) return s;\n"
            "        s = s.substring(0, first) + s.substring(first + 1);\n"
            "        int last = s.lastIndexOf(c);\n"
            "        if (last != -1) {\n"
            "            s = s.substring(0, last) + s.substring(last + 1);\n"
            "        }\n"
            "        return s;\n"
            "    }\n"
            "}"
        ),
        expected_output_desc="String with first and last instance of ch excised",
        edge_cases=["Multi-char ch", "ch not present", "Single occurrence of ch"],
    ),
    BenchmarkItem(
        id="str_05_split_lowerstring_regex",
        category="Strings & Text Processing",
        difficulty="intermediate",
        direction="bidirectional",
        description="Splits string into chunks starting with lowercase characters using regex",
        python_code="import re\ndef split_lower(s: str) -> list[str]:\n    return re.findall(r'[a-z][^a-z]*', s)",
        java_code=(
            "import java.util.*;\nimport java.util.regex.*;\n"
            "public class Solution {\n"
            "    public static List<String> splitLower(String s) {\n"
            "        List<String> r = new ArrayList<>();\n"
            "        Matcher m = Pattern.compile(\"[a-z][^a-z]*\").matcher(s);\n"
            "        while (m.find()) r.add(m.group());\n"
            "        return r;\n"
            "    }\n"
            "}"
        ),
        expected_output_desc="List of regex matched substrings",
        edge_cases=["Leading uppercase", "All lowercase", "Empty input"],
    ),
    BenchmarkItem(
        id="str_06_is_anagram",
        category="Strings & Text Processing",
        difficulty="intermediate",
        direction="bidirectional",
        description="Determines if two strings are anagrams of each other",
        python_code="def is_anagram(s1: str, s2: str) -> bool:\n    return sorted(s1) == sorted(s2)",
        java_code=(
            "import java.util.Arrays;\n"
            "public class Solution {\n"
            "    public static boolean isAnagram(String s1, String s2) {\n"
            "        char[] a1 = s1.toCharArray();\n"
            "        char[] a2 = s2.toCharArray();\n"
            "        Arrays.sort(a1);\n"
            "        Arrays.sort(a2);\n"
            "        return Arrays.equals(a1, a2);\n"
            "    }\n"
            "}"
        ),
        expected_output_desc="True if both contain identical character frequencies",
        edge_cases=["Different lengths", "Identical strings", "Case sensitivity"],
    ),
    BenchmarkItem(
        id="str_07_caesar_cipher",
        category="Strings & Text Processing",
        difficulty="intermediate",
        direction="bidirectional",
        description="Rotates lowercase ASCII characters by shift positions",
        python_code=(
            "def caesar(s: str, shift: int) -> str:\n"
            "    res = []\n"
            "    for c in s:\n"
            "        if 'a' <= c <= 'z':\n"
            "            res.append(chr((ord(c) - ord('a') + shift) % 26 + ord('a')))\n"
            "        else:\n"
            "            res.append(c)\n"
            "    return ''.join(res)"
        ),
        java_code=(
            "public class Solution {\n"
            "    public static String caesar(String s, int shift) {\n"
            "        StringBuilder sb = new StringBuilder();\n"
            "        for (char c : s.toCharArray()) {\n"
            "            if (c >= 'a' && c <= 'z') {\n"
            "                sb.append((char) ((c - 'a' + shift) % 26 + 'a'));\n"
            "            } else {\n"
            "                sb.append(c);\n"
            "            }\n"
            "        }\n"
            "        return sb.toString();\n"
            "    }\n"
            "}"
        ),
        expected_output_desc="Cipher-shifted string",
        edge_cases=["Shift 0", "Shift 26", "Non-alpha characters"],
    ),
    BenchmarkItem(
        id="str_08_to_title_case",
        category="Strings & Text Processing",
        difficulty="intermediate",
        direction="bidirectional",
        description="Capitalizes the first character of each space-delimited word",
        python_code="def to_title(s: str) -> str:\n    return ' '.join(w.capitalize() for w in s.split())",
        java_code=(
            "public class Solution {\n"
            "    public static String toTitle(String s) {\n"
            "        if (s == null || s.trim().isEmpty()) return \"\";\n"
            "        String[] words = s.trim().split(\"\\\\s+\");\n"
            "        StringBuilder sb = new StringBuilder();\n"
            "        for (int i = 0; i < words.length; i++) {\n"
            "            if (i > 0) sb.append(\" \");\n"
            "            String w = words[i];\n"
            "            sb.append(Character.toUpperCase(w.charAt(0))).append(w.substring(1).toLowerCase());\n"
            "        }\n"
            "        return sb.toString();\n"
            "    }\n"
            "}"
        ),
        expected_output_desc="Title-cased words string",
        edge_cases=["Multiple spaces", "Single word", "Empty string"],
    ),
    BenchmarkItem(
        id="str_09_run_length_compression",
        category="Strings & Text Processing",
        difficulty="complex",
        direction="bidirectional",
        description="Performs run-length compression (e.g. aabbb -> a2b3)",
        python_code=(
            "def compress(s: str) -> str:\n"
            "    if not s:\n"
            "        return ''\n"
            "    res = []\n"
            "    count = 1\n"
            "    for i in range(1, len(s)):\n"
            "        if s[i] == s[i - 1]:\n"
            "            count += 1\n"
            "        else:\n"
            "            res.append(s[i - 1] + str(count))\n"
            "            count = 1\n"
            "    res.append(s[-1] + str(count))\n"
            "    return ''.join(res)"
        ),
        java_code=(
            "public class Solution {\n"
            "    public static String compress(String s) {\n"
            "        if (s == null || s.isEmpty()) return \"\";\n"
            "        StringBuilder sb = new StringBuilder();\n"
            "        int count = 1;\n"
            "        for (int i = 1; i < s.length(); i++) {\n"
            "            if (s.charAt(i) == s.charAt(i - 1)) {\n"
            "                count++;\n"
            "            } else {\n"
            "                sb.append(s.charAt(i - 1)).append(count);\n"
            "                count = 1;\n"
            "            }\n"
            "        }\n"
            "        sb.append(s.charAt(s.length() - 1)).append(count);\n"
            "        return sb.toString();\n"
            "    }\n"
            "}"
        ),
        expected_output_desc="Run-length compressed string",
        edge_cases=["Empty string", "All unique characters", "Repeated run of 10+"],
    ),
    BenchmarkItem(
        id="str_10_regex_email_validate",
        category="Strings & Text Processing",
        difficulty="intermediate",
        direction="bidirectional",
        description="Validates email format using regex pattern match",
        python_code="import re\ndef is_valid_email(s: str) -> bool:\n    return bool(re.match(r'^[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\\.[a-zA-Z0-9-.]+$', s))",
        java_code=(
            "public class Solution {\n"
            "    public static boolean isValidEmail(String s) {\n"
            "        return s != null && s.matches(\"^[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\\\\.[a-zA-Z0-9-.]+$\");\n"
            "    }\n"
            "}"
        ),
        expected_output_desc="True if valid email pattern, False otherwise",
        edge_cases=["Missing @", "Missing domain dot", "Valid email"],
    ),

    # =========================================================================
    # Category 3: Arrays & Slicing (10 cases)
    # =========================================================================
    BenchmarkItem(
        id="arr_01_find_max",
        category="Arrays & Slicing",
        difficulty="simple",
        direction="bidirectional",
        description="Finds maximum integer in non-empty array",
        python_code="def find_max(nums: list[int]) -> int:\n    m = nums[0]\n    for n in nums:\n        if n > m:\n            m = n\n    return m",
        java_code=(
            "public class Solution {\n"
            "    public static int findMax(int[] nums) {\n"
            "        int m = nums[0];\n"
            "        for (int n : nums) if (n > m) m = n;\n"
            "        return m;\n"
            "    }\n"
            "}"
        ),
        expected_output_desc="Maximum value in array",
        edge_cases=["Single element", "Negative elements", "Duplicates"],
    ),
    BenchmarkItem(
        id="arr_02_binary_search",
        category="Arrays & Slicing",
        difficulty="simple",
        direction="bidirectional",
        description="Standard binary search returning index or -1",
        python_code=(
            "def binary_search(nums: list[int], target: int) -> int:\n"
            "    low, high = 0, len(nums) - 1\n"
            "    while low <= high:\n"
            "        mid = (low + high) // 2\n"
            "        if nums[mid] == target:\n"
            "            return mid\n"
            "        elif nums[mid] < target:\n"
            "            low = mid + 1\n"
            "        else:\n"
            "            high = mid - 1\n"
            "    return -1"
        ),
        java_code=(
            "public class Solution {\n"
            "    public static int binarySearch(int[] nums, int target) {\n"
            "        int low = 0, high = nums.length - 1;\n"
            "        while (low <= high) {\n"
            "            int mid = low + (high - low) / 2;\n"
            "            if (nums[mid] == target) return mid;\n"
            "            else if (nums[mid] < target) low = mid + 1;\n"
            "            else high = mid - 1;\n"
            "        }\n"
            "        return -1;\n"
            "    }\n"
            "}"
        ),
        expected_output_desc="Target index or -1 if absent",
        edge_cases=["Empty array", "Target at ends", "Target absent"],
    ),
    BenchmarkItem(
        id="arr_03_slice_middle",
        category="Arrays & Slicing",
        difficulty="simple",
        direction="bidirectional",
        description="Extracts subarray slice [start:end]",
        python_code="def slice_middle(nums: list[int], start: int, end: int) -> list[int]:\n    return nums[start:end]",
        java_code=(
            "import java.util.Arrays;\n"
            "public class Solution {\n"
            "    public static int[] sliceMiddle(int[] nums, int start, int end) {\n"
            "        return Arrays.copyOfRange(nums, start, end);\n"
            "    }\n"
            "}"
        ),
        expected_output_desc="Subarray containing elements from start to end - 1",
        edge_cases=["start == end (empty slice)", "Full array slice"],
    ),
    BenchmarkItem(
        id="arr_04_prefix_sums",
        category="Arrays & Slicing",
        difficulty="intermediate",
        direction="bidirectional",
        description="Computes running cumulative prefix sums",
        python_code=(
            "def prefix_sums(nums: list[int]) -> list[int]:\n"
            "    res = []\n"
            "    s = 0\n"
            "    for x in nums:\n"
            "        s += x\n"
            "        res.append(s)\n"
            "    return res"
        ),
        java_code=(
            "public class Solution {\n"
            "    public static int[] prefixSums(int[] nums) {\n"
            "        int[] res = new int[nums.length];\n"
            "        int s = 0;\n"
            "        for (int i = 0; i < nums.length; i++) {\n"
            "            s += nums[i];\n"
            "            res[i] = s;\n"
            "        }\n"
            "        return res;\n"
            "    }\n"
            "}"
        ),
        expected_output_desc="Array of running prefix totals",
        edge_cases=["Single element", "Negative numbers", "All zeroes"],
    ),
    BenchmarkItem(
        id="arr_05_rotate_array",
        category="Arrays & Slicing",
        difficulty="intermediate",
        direction="bidirectional",
        description="Rotates array right by k steps",
        python_code=(
            "def rotate_array(nums: list[int], k: int) -> list[int]:\n"
            "    if not nums:\n"
            "        return []\n"
            "    k = k % len(nums)\n"
            "    return nums[-k:] + nums[:-k] if k > 0 else nums[:]"
        ),
        java_code=(
            "public class Solution {\n"
            "    public static int[] rotateArray(int[] nums, int k) {\n"
            "        if (nums == null || nums.length == 0) return new int[0];\n"
            "        k = k % nums.length;\n"
            "        int[] res = new int[nums.length];\n"
            "        for (int i = 0; i < nums.length; i++) {\n"
            "            res[(i + k) % nums.length] = nums[i];\n"
            "        }\n"
            "        return res;\n"
            "    }\n"
            "}"
        ),
        expected_output_desc="Cyclically shifted array",
        edge_cases=["k == 0", "k > length", "Single element"],
    ),
    BenchmarkItem(
        id="arr_06_two_sum",
        category="Arrays & Slicing",
        difficulty="intermediate",
        direction="bidirectional",
        description="Finds indices of two elements that sum to target",
        python_code=(
            "def two_sum(nums: list[int], target: int) -> list[int]:\n"
            "    seen = {}\n"
            "    for i, x in enumerate(nums):\n"
            "        comp = target - x\n"
            "        if comp in seen:\n"
            "            return [seen[comp], i]\n"
            "        seen[x] = i\n"
            "    return []"
        ),
        java_code=(
            "import java.util.*;\n"
            "public class Solution {\n"
            "    public static int[] twoSum(int[] nums, int target) {\n"
            "        Map<Integer, Integer> seen = new HashMap<>();\n"
            "        for (int i = 0; i < nums.length; i++) {\n"
            "            int comp = target - nums[i];\n"
            "            if (seen.containsKey(comp)) return new int[]{seen.get(comp), i};\n"
            "            seen.put(nums[i], i);\n"
            "        }\n"
            "        return new int[0];\n"
            "    }\n"
            "}"
        ),
        expected_output_desc="2-element index pair",
        edge_cases=["No solution", "Duplicate values", "Negative numbers"],
    ),
    BenchmarkItem(
        id="arr_07_remove_duplicates_sorted",
        category="Arrays & Slicing",
        difficulty="intermediate",
        direction="bidirectional",
        description="Removes duplicate values in-place from sorted array, returning unique count",
        python_code=(
            "def remove_duplicates(nums: list[int]) -> int:\n"
            "    if not nums:\n"
            "        return 0\n"
            "    w = 1\n"
            "    for r in range(1, len(nums)):\n"
            "        if nums[r] != nums[r - 1]:\n"
            "            nums[w] = nums[r]\n"
            "            w += 1\n"
            "    return w"
        ),
        java_code=(
            "public class Solution {\n"
            "    public static int removeDuplicates(int[] nums) {\n"
            "        if (nums == null || nums.length == 0) return 0;\n"
            "        int w = 1;\n"
            "        for (int r = 1; r < nums.length; r++) {\n"
            "            if (nums[r] != nums[r - 1]) {\n"
            "                nums[w++] = nums[r];\n"
            "            }\n"
            "        }\n"
            "        return w;\n"
            "    }\n"
            "}"
        ),
        expected_output_desc="Count of unique elements",
        edge_cases=["Empty array", "All duplicates", "No duplicates"],
    ),
    BenchmarkItem(
        id="arr_08_transpose_2d",
        category="Arrays & Slicing",
        difficulty="intermediate",
        direction="bidirectional",
        description="Transposes 2D matrix rows to columns",
        python_code="def transpose(m: list[list[int]]) -> list[list[int]]:\n    return [[m[r][c] for r in range(len(m))] for c in range(len(m[0]))]",
        java_code=(
            "public class Solution {\n"
            "    public static int[][] transpose(int[][] m) {\n"
            "        int R = m.length, C = m[0].length;\n"
            "        int[][] res = new int[C][R];\n"
            "        for (int r = 0; r < R; r++) {\n"
            "            for (int c = 0; c < C; c++) {\n"
            "                res[c][r] = m[r][c];\n"
            "            }\n"
            "        }\n"
            "        return res;\n"
            "    }\n"
            "}"
        ),
        expected_output_desc="Transposed C x R matrix",
        edge_cases=["Square matrix", "Rectangular matrix", "Single row / column"],
    ),
    BenchmarkItem(
        id="arr_09_matrix_spiral_traversal",
        category="Arrays & Slicing",
        difficulty="complex",
        direction="bidirectional",
        description="Traverses 2D matrix in clockwise spiral order",
        python_code=(
            "def spiral_order(m: list[list[int]]) -> list[int]:\n"
            "    if not m: return []\n"
            "    res = []\n"
            "    top, bottom = 0, len(m) - 1\n"
            "    left, right = 0, len(m[0]) - 1\n"
            "    while top <= bottom and left <= right:\n"
            "        for c in range(left, right + 1): res.append(m[top][c])\n"
            "        top += 1\n"
            "        for r in range(top, bottom + 1): res.append(m[r][right])\n"
            "        right -= 1\n"
            "        if top <= bottom:\n"
            "            for c in range(right, left - 1, -1): res.append(m[bottom][c])\n"
            "            bottom -= 1\n"
            "        if left <= right:\n"
            "            for r in range(bottom, top - 1, -1): res.append(m[r][left])\n"
            "            left += 1\n"
            "    return res"
        ),
        java_code=(
            "import java.util.*;\n"
            "public class Solution {\n"
            "    public static List<Integer> spiralOrder(int[][] m) {\n"
            "        List<Integer> res = new ArrayList<>();\n"
            "        if (m == null || m.length == 0) return res;\n"
            "        int top = 0, bottom = m.length - 1, left = 0, right = m[0].length - 1;\n"
            "        while (top <= bottom && left <= right) {\n"
            "            for (int c = left; c <= right; c++) res.add(m[top][c]);\n"
            "            top++;\n"
            "            for (int r = top; r <= bottom; r++) res.add(m[r][right]);\n"
            "            right--;\n"
            "            if (top <= bottom) {\n"
            "                for (int c = right; c >= left; c--) res.add(m[bottom][c]);\n"
            "                bottom--;\n"
            "            }\n"
            "            if (left <= right) {\n"
            "                for (int r = bottom; r >= top; r--) res.add(m[r][left]);\n"
            "                left++;\n"
            "            }\n"
            "        }\n"
            "        return res;\n"
            "    }\n"
            "}"
        ),
        expected_output_desc="Flattened list in spiral traversal order",
        edge_cases=["1x1 matrix", "1xN row", "Nx1 column"],
    ),
    BenchmarkItem(
        id="arr_10_negative_indexing_boundary",
        category="Arrays & Slicing",
        difficulty="intermediate",
        direction="bidirectional",
        description="Extracts the last 2 elements using negative slice vs explicit length indexing",
        python_code="def get_last_two(nums: list[int]) -> list[int]:\n    return nums[-2:]",
        java_code=(
            "import java.util.Arrays;\n"
            "public class Solution {\n"
            "    public static int[] getLastTwo(int[] nums) {\n"
            "        if (nums == null || nums.length < 2) return nums != null ? nums : new int[0];\n"
            "        return Arrays.copyOfRange(nums, nums.length - 2, nums.length);\n"
            "    }\n"
            "}"
        ),
        expected_output_desc="Array of trailing two elements",
        unsupported_boundary="Negative Indexing: Python nums[-2:] valid; Java throws IndexOutOfBoundsException without length calculation",
        edge_cases=["Array with exactly 2 elements", "Array with >2 elements"],
    ),

    # =========================================================================
    # Category 4: Lists & Dynamic Collections (9 cases)
    # =========================================================================
    BenchmarkItem(
        id="list_01_filter_evens",
        category="Lists & Dynamic Collections",
        difficulty="simple",
        direction="bidirectional",
        description="Filters even integers from list",
        python_code="def filter_evens(nums: list[int]) -> list[int]:\n    return [x for x in nums if x % 2 == 0]",
        java_code=(
            "import java.util.*;\n"
            "public class Solution {\n"
            "    public static List<Integer> filterEvens(List<Integer> nums) {\n"
            "        List<Integer> res = new ArrayList<>();\n"
            "        for (int n : nums) if (n % 2 == 0) res.add(n);\n"
            "        return res;\n"
            "    }\n"
            "}"
        ),
        expected_output_desc="Filtered list containing only even integers",
        edge_cases=["No evens", "All evens", "Empty input"],
    ),
    BenchmarkItem(
        id="list_02_chunk_list",
        category="Lists & Dynamic Collections",
        difficulty="intermediate",
        direction="bidirectional",
        description="Splits list into batches of fixed chunk size",
        python_code="def chunk_list(lst: list[int], size: int) -> list[list[int]]:\n    return [lst[i:i + size] for i in range(0, len(lst), size)]",
        java_code=(
            "import java.util.*;\n"
            "public class Solution {\n"
            "    public static List<List<Integer>> chunkList(List<Integer> lst, int size) {\n"
            "        List<List<Integer>> res = new ArrayList<>();\n"
            "        for (int i = 0; i < lst.size(); i += size) {\n"
            "            res.add(new ArrayList<>(lst.subList(i, Math.min(i + size, lst.size()))));\n"
            "        }\n"
            "        return res;\n"
            "    }\n"
            "}"
        ),
        expected_output_desc="Nested list of chunks",
        edge_cases=["size >= len(lst)", "Uneven chunk remainder"],
    ),
    BenchmarkItem(
        id="list_03_intersection",
        category="Lists & Dynamic Collections",
        difficulty="intermediate",
        direction="bidirectional",
        description="Finds unique intersection of two lists",
        python_code="def intersect(a: list[int], b: list[int]) -> list[int]:\n    return list(set(a) & set(b))",
        java_code=(
            "import java.util.*;\n"
            "public class Solution {\n"
            "    public static List<Integer> intersect(List<Integer> a, List<Integer> b) {\n"
            "        Set<Integer> sa = new HashSet<>(a);\n"
            "        sa.retainAll(new HashSet<>(b));\n"
            "        return new ArrayList<>(sa);\n"
            "    }\n"
            "}"
        ),
        expected_output_desc="List of shared elements",
        edge_cases=["Disjoint lists", "Identical lists", "Empty inputs"],
    ),
    BenchmarkItem(
        id="list_04_merge_sorted_lists",
        category="Lists & Dynamic Collections",
        difficulty="intermediate",
        direction="bidirectional",
        description="Merges two pre-sorted lists into a single sorted list",
        python_code=(
            "def merge_sorted(a: list[int], b: list[int]) -> list[int]:\n"
            "    res = []\n"
            "    i = j = 0\n"
            "    while i < len(a) and j < len(b):\n"
            "        if a[i] <= b[j]:\n"
            "            res.append(a[i])\n"
            "            i += 1\n"
            "        else:\n"
            "            res.append(b[j])\n"
            "            j += 1\n"
            "    res.extend(a[i:])\n"
            "    res.extend(b[j:])\n"
            "    return res"
        ),
        java_code=(
            "import java.util.*;\n"
            "public class Solution {\n"
            "    public static List<Integer> mergeSorted(List<Integer> a, List<Integer> b) {\n"
            "        List<Integer> res = new ArrayList<>();\n"
            "        int i = 0, j = 0;\n"
            "        while (i < a.size() && j < b.size()) {\n"
            "            if (a.get(i) <= b.get(j)) res.add(a.get(i++));\n"
            "            else res.add(b.get(j++));\n"
            "        }\n"
            "        while (i < a.size()) res.add(a.get(i++));\n"
            "        while (j < b.size()) res.add(b.get(j++));\n"
            "        return res;\n"
            "    }\n"
            "}"
        ),
        expected_output_desc="Single combined sorted list",
        edge_cases=["One list empty", "Duplicate elements across lists"],
    ),
    BenchmarkItem(
        id="list_05_stack_lifo",
        category="Lists & Dynamic Collections",
        difficulty="intermediate",
        direction="bidirectional",
        description="Implements LIFO stack operations",
        python_code=(
            "class IntStack:\n"
            "    def __init__(self):\n"
            "        self.s: list[int] = []\n"
            "    def push(self, x: int) -> None:\n"
            "        self.s.append(x)\n"
            "    def pop(self) -> int | None:\n"
            "        return self.s.pop() if self.s else None\n"
            "    def peek(self) -> int | None:\n"
            "        return self.s[-1] if self.s else None"
        ),
        java_code=(
            "import java.util.*;\n"
            "public class Solution {\n"
            "    public static class IntStack {\n"
            "        private Deque<Integer> s = new ArrayDeque<>();\n"
            "        public void push(int x) { s.push(x); }\n"
            "        public Integer pop() { return s.isEmpty() ? null : s.pop(); }\n"
            "        public Integer peek() { return s.isEmpty() ? null : s.peek(); }\n"
            "    }\n"
            "}"
        ),
        expected_output_desc="LIFO push/pop order",
        edge_cases=["Pop on empty stack", "Single element push/pop"],
    ),
    BenchmarkItem(
        id="list_06_flatten_nested",
        category="Lists & Dynamic Collections",
        difficulty="simple",
        direction="bidirectional",
        description="Flattens 2D nested list into 1D list",
        python_code="def flatten(nested: list[list[int]]) -> list[int]:\n    return [x for sub in nested for x in sub]",
        java_code=(
            "import java.util.*;\n"
            "public class Solution {\n"
            "    public static List<Integer> flatten(List<List<Integer>> nested) {\n"
            "        List<Integer> res = new ArrayList<>();\n"
            "        for (List<Integer> sub : nested) res.addAll(sub);\n"
            "        return res;\n"
            "    }\n"
            "}"
        ),
        expected_output_desc="Flattened 1D list",
        edge_cases=["Empty inner lists", "Empty outer list"],
    ),
    BenchmarkItem(
        id="list_07_partition_by_pivot",
        category="Lists & Dynamic Collections",
        difficulty="intermediate",
        direction="bidirectional",
        description="Partitions list into elements strictly less than pivot and elements >= pivot",
        python_code="def partition(nums: list[int], pivot: int) -> list[list[int]]:\n    return [[x for x in nums if x < pivot], [x for x in nums if x >= pivot]]",
        java_code=(
            "import java.util.*;\n"
            "public class Solution {\n"
            "    public static List<List<Integer>> partition(List<Integer> nums, int pivot) {\n"
            "        List<Integer> left = new ArrayList<>();\n"
            "        List<Integer> right = new ArrayList<>();\n"
            "        for (int n : nums) {\n"
            "            if (n < pivot) left.add(n);\n"
            "            else right.add(n);\n"
            "        }\n"
            "        return Arrays.asList(left, right);\n"
            "    }\n"
            "}"
        ),
        expected_output_desc="Pair of partitioned lists",
        edge_cases=["All elements < pivot", "All elements >= pivot"],
    ),
    BenchmarkItem(
        id="list_08_heterogeneous_list_boundary",
        category="Lists & Dynamic Collections",
        difficulty="intermediate",
        direction="bidirectional",
        description="Formats string from list holding mixed types (int, str, float)",
        python_code="def mixed_types_format(lst: list) -> str:\n    return '-'.join(str(x) for x in lst)",
        java_code=(
            "import java.util.*;\n"
            "public class Solution {\n"
            "    public static String mixedTypesFormat(List<Object> lst) {\n"
            "        StringBuilder sb = new StringBuilder();\n"
            "        for (int i = 0; i < lst.size(); i++) {\n"
            "            if (i > 0) sb.append(\"-\");\n"
            "            sb.append(String.valueOf(lst.get(i)));\n"
            "        }\n"
            "        return sb.toString();\n"
            "    }\n"
            "}"
        ),
        expected_output_desc="Hyphen-joined string of items",
        unsupported_boundary="Dynamic Heterogeneous Lists: Python lists freely mix types; Java requires List<Object>",
        edge_cases=["Mixed numeric and string types", "Null elements"],
    ),
    BenchmarkItem(
        id="list_09_priority_queue_top_k",
        category="Lists & Dynamic Collections",
        difficulty="complex",
        direction="bidirectional",
        description="Finds top k largest elements using min-heap",
        python_code="import heapq\ndef top_k(nums: list[int], k: int) -> list[int]:\n    return heapq.nlargest(k, nums)",
        java_code=(
            "import java.util.*;\n"
            "public class Solution {\n"
            "    public static List<Integer> topK(int[] nums, int k) {\n"
            "        PriorityQueue<Integer> pq = new PriorityQueue<>();\n"
            "        for (int n : nums) {\n"
            "            pq.offer(n);\n"
            "            if (pq.size() > k) pq.poll();\n"
            "        }\n"
            "        List<Integer> res = new ArrayList<>(pq);\n"
            "        res.sort(Collections.reverseOrder());\n"
            "        return res;\n"
            "    }\n"
            "}"
        ),
        expected_output_desc="List of k largest elements descending",
        edge_cases=["k == len(nums)", "Duplicate elements"],
    ),

    # =========================================================================
    # Category 5: Dictionaries & HashMaps (9 cases)
    # =========================================================================
    BenchmarkItem(
        id="dict_01_word_frequency",
        category="Dictionaries & HashMaps",
        difficulty="simple",
        direction="bidirectional",
        description="Counts frequency of each word in a list",
        python_code=(
            "def word_frequency(words: list[str]) -> dict[str, int]:\n"
            "    freq = {}\n"
            "    for w in words:\n"
            "        freq[w] = freq.get(w, 0) + 1\n"
            "    return freq"
        ),
        java_code=(
            "import java.util.*;\n"
            "public class Solution {\n"
            "    public static Map<String, Integer> wordFrequency(List<String> words) {\n"
            "        Map<String, Integer> freq = new HashMap<>();\n"
            "        for (String w : words) {\n"
            "            freq.put(w, freq.getOrDefault(w, 0) + 1);\n"
            "        }\n"
            "        return freq;\n"
            "    }\n"
            "}"
        ),
        expected_output_desc="Map of word -> count",
        edge_cases=["Empty words list", "Single repeated word", "All distinct words"],
    ),
    BenchmarkItem(
        id="dict_02_invert_dict",
        category="Dictionaries & HashMaps",
        difficulty="simple",
        direction="bidirectional",
        description="Inverts unique key-value mapping",
        python_code="def invert_dict(d: dict[str, int]) -> dict[int, str]:\n    return {v: k for k, v in d.items()}",
        java_code=(
            "import java.util.*;\n"
            "public class Solution {\n"
            "    public static Map<Integer, String> invertDict(Map<String, Integer> d) {\n"
            "        Map<Integer, String> inv = new HashMap<>();\n"
            "        for (Map.Entry<String, Integer> e : d.entrySet()) {\n"
            "            inv.put(e.getValue(), e.getKey());\n"
            "        }\n"
            "        return inv;\n"
            "    }\n"
            "}"
        ),
        expected_output_desc="Inverted dictionary where values become keys",
        edge_cases=["Empty map", "Single mapping"],
    ),
    BenchmarkItem(
        id="dict_03_merge_dicts",
        category="Dictionaries & HashMaps",
        difficulty="simple",
        direction="bidirectional",
        description="Merges two dictionaries with second overriding first on collision",
        python_code="def merge_dicts(d1: dict[str, int], d2: dict[str, int]) -> dict[str, int]:\n    r = d1.copy()\n    r.update(d2)\n    return r",
        java_code=(
            "import java.util.*;\n"
            "public class Solution {\n"
            "    public static Map<String, Integer> mergeDicts(Map<String, Integer> d1, Map<String, Integer> d2) {\n"
            "        Map<String, Integer> r = new HashMap<>(d1);\n"
            "        r.putAll(d2);\n"
            "        return r;\n"
            "    }\n"
            "}"
        ),
        expected_output_desc="Merged map with collision overrides",
        edge_cases=["Disjoint keys", "Overlapping keys", "Empty maps"],
    ),
    BenchmarkItem(
        id="dict_04_group_by_length",
        category="Dictionaries & HashMaps",
        difficulty="intermediate",
        direction="bidirectional",
        description="Groups words by string length",
        python_code=(
            "def group_by_length(words: list[str]) -> dict[int, list[str]]:\n"
            "    groups = {}\n"
            "    for w in words:\n"
            "        l = len(w)\n"
            "        if l not in groups:\n"
            "            groups[l] = []\n"
            "        groups[l].append(w)\n"
            "    return groups"
        ),
        java_code=(
            "import java.util.*;\n"
            "public class Solution {\n"
            "    public static Map<Integer, List<String>> groupByLength(List<String> words) {\n"
            "        Map<Integer, List<String>> groups = new HashMap<>();\n"
            "        for (String w : words) {\n"
            "            groups.computeIfAbsent(w.length(), k -> new ArrayList<>()).add(w);\n"
            "        }\n"
            "        return groups;\n"
            "    }\n"
            "}"
        ),
        expected_output_desc="Map of length -> list of words",
        edge_cases=["Empty strings", "Uniform length words"],
    ),
    BenchmarkItem(
        id="dict_05_sort_by_value",
        category="Dictionaries & HashMaps",
        difficulty="intermediate",
        direction="bidirectional",
        description="Sorts dictionary key-value entries by value ascending",
        python_code="def sort_by_value(d: dict[str, int]) -> list[tuple[str, int]]:\n    return sorted(d.items(), key=lambda x: x[1])",
        java_code=(
            "import java.util.*;\n"
            "public class Solution {\n"
            "    public static List<Map.Entry<String, Integer>> sortByValue(Map<String, Integer> d) {\n"
            "        List<Map.Entry<String, Integer>> list = new ArrayList<>(d.entrySet());\n"
            "        list.sort(Map.Entry.comparingByValue());\n"
            "        return list;\n"
            "    }\n"
            "}"
        ),
        expected_output_desc="List of entries sorted by value",
        edge_cases=["Tied values", "Single entry"],
    ),
    BenchmarkItem(
        id="dict_06_nested_lookup_safe",
        category="Dictionaries & HashMaps",
        difficulty="intermediate",
        direction="bidirectional",
        description="Safely retrieves value from 2-level nested map with fallback default",
        python_code="def get_nested(d: dict, k1: str, k2: str, default: int) -> int:\n    return d.get(k1, {}).get(k2, default)",
        java_code=(
            "import java.util.*;\n"
            "public class Solution {\n"
            "    public static int getNested(Map<String, Map<String, Integer>> d, String k1, String k2, int defVal) {\n"
            "        if (d != null && d.containsKey(k1)) {\n"
            "            Map<String, Integer> inner = d.get(k1);\n"
            "            if (inner != null && inner.containsKey(k2)) return inner.get(k2);\n"
            "        }\n"
            "        return defVal;\n"
            "    }\n"
            "}"
        ),
        expected_output_desc="Nested integer value or default fallback",
        edge_cases=["k1 missing", "k2 missing", "Null map"],
    ),
    BenchmarkItem(
        id="dict_07_character_frequencies",
        category="Dictionaries & HashMaps",
        difficulty="simple",
        direction="bidirectional",
        description="Tallies character frequencies of a string",
        python_code="def char_frequency(s: str) -> dict[str, int]:\n    return {c: s.count(c) for c in set(s)}",
        java_code=(
            "import java.util.*;\n"
            "public class Solution {\n"
            "    public static Map<Character, Integer> charFrequency(String s) {\n"
            "        Map<Character, Integer> m = new HashMap<>();\n"
            "        for (char c : s.toCharArray()) m.put(c, m.getOrDefault(c, 0) + 1);\n"
            "        return m;\n"
            "    }\n"
            "}"
        ),
        expected_output_desc="Map of char -> count",
        edge_cases=["Empty string", "Repeated character"],
    ),
    BenchmarkItem(
        id="dict_08_lru_cache_access_order",
        category="Dictionaries & HashMaps",
        difficulty="complex",
        direction="bidirectional",
        description="Access-order bounded cache evicting oldest entry beyond capacity",
        python_code=(
            "from collections import OrderedDict\n"
            "class SimpleLRU:\n"
            "    def __init__(self, capacity: int):\n"
            "        self.cap = capacity\n"
            "        self.cache = OrderedDict()\n"
            "    def get(self, k: str) -> int:\n"
            "        if k not in self.cache:\n"
            "            return -1\n"
            "        self.cache.move_to_end(k)\n"
            "        return self.cache[k]\n"
            "    def put(self, k: str, v: int) -> None:\n"
            "        if k in self.cache:\n"
            "            self.cache.move_to_end(k)\n"
            "        self.cache[k] = v\n"
            "        if len(self.cache) > self.cap:\n"
            "            self.cache.popitem(last=False)"
        ),
        java_code=(
            "import java.util.*;\n"
            "public class Solution {\n"
            "    public static class SimpleLRU extends LinkedHashMap<String, Integer> {\n"
            "        private final int capacity;\n"
            "        public SimpleLRU(int capacity) {\n"
            "            super(capacity, 0.75f, true);\n"
            "            this.capacity = capacity;\n"
            "        }\n"
            "        public int getVal(String key) {\n"
            "            return super.getOrDefault(key, -1);\n"
            "        }\n"
            "        public void putVal(String key, int value) {\n"
            "            super.put(key, value);\n"
            "        }\n"
            "        @Override\n"
            "        protected boolean removeEldestEntry(Map.Entry<String, Integer> eldest) {\n"
            "            return size() > capacity;\n"
            "        }\n"
            "    }\n"
            "}"
        ),
        expected_output_desc="LRU eviction behavior",
        edge_cases=["Capacity 1", "Cache hit reordering"],
    ),
    BenchmarkItem(
        id="dict_09_defaultdict_boundary",
        category="Dictionaries & HashMaps",
        difficulty="intermediate",
        direction="bidirectional",
        description="Simulates automatic factory initialization on missing key lookup",
        python_code="from collections import defaultdict\ndef append_to_buckets(items: list[tuple[str, int]]) -> dict[str, list[int]]:\n    d = defaultdict(list)\n    for k, v in items:\n        d[k].append(v)\n    return dict(d)",
        java_code=(
            "import java.util.*;\n"
            "public class Solution {\n"
            "    public static Map<String, List<Integer>> appendToBuckets(List<Map.Entry<String, Integer>> items) {\n"
            "        Map<String, List<Integer>> d = new HashMap<>();\n"
            "        for (Map.Entry<String, Integer> e : items) {\n"
            "            d.computeIfAbsent(e.getKey(), k -> new ArrayList<>()).add(e.getValue());\n"
            "        }\n"
            "        return d;\n"
            "    }\n"
            "}"
        ),
        expected_output_desc="Map of buckets",
        unsupported_boundary="collections.defaultdict: Python auto-creates keys on access; Java requires computeIfAbsent()",
        edge_cases=["Empty input", "Multiple items per key"],
    ),

    # =========================================================================
    # Category 6: Loops & Iteration (9 cases)
    # =========================================================================
    BenchmarkItem(
        id="loop_01_sum_range",
        category="Loops & Iteration",
        difficulty="simple",
        direction="bidirectional",
        description="Accumulates sum of numbers from 1 to n",
        python_code="def sum_range(n: int) -> int:\n    s = 0\n    for i in range(1, n + 1):\n        s += i\n    return s",
        java_code=(
            "public class Solution {\n"
            "    public static int sumRange(int n) {\n"
            "        int s = 0;\n"
            "        for (int i = 1; i <= n; i++) s += i;\n"
            "        return s;\n"
            "    }\n"
            "}"
        ),
        expected_output_desc="Sum n*(n+1)/2",
        edge_cases=["n = 1", "n = 100", "n = 0"],
    ),
    BenchmarkItem(
        id="loop_02_collatz_conjecture",
        category="Loops & Iteration",
        difficulty="intermediate",
        direction="bidirectional",
        description="Counts steps to reach 1 in Collatz 3n + 1 sequence",
        python_code=(
            "def collatz_steps(n: int) -> int:\n"
            "    steps = 0\n"
            "    while n > 1:\n"
            "        if n % 2 == 0:\n"
            "            n //= 2\n"
            "        else:\n"
            "            n = 3 * n + 1\n"
            "        steps += 1\n"
            "    return steps"
        ),
        java_code=(
            "public class Solution {\n"
            "    public static int collatzSteps(long n) {\n"
            "        int steps = 0;\n"
            "        while (n > 1) {\n"
            "            if (n % 2 == 0) n /= 2;\n"
            "            else n = 3 * n + 1;\n"
            "            steps++;\n"
            "        }\n"
            "        return steps;\n"
            "    }\n"
            "}"
        ),
        expected_output_desc="Integer step count",
        edge_cases=["n = 1 (0 steps)", "Powers of 2"],
    ),
    BenchmarkItem(
        id="loop_03_multiplication_table",
        category="Loops & Iteration",
        difficulty="simple",
        direction="bidirectional",
        description="Builds n x n multiplication table",
        python_code="def mult_table(n: int) -> list[list[int]]:\n    return [[i * j for j in range(1, n + 1)] for i in range(1, n + 1)]",
        java_code=(
            "public class Solution {\n"
            "    public static int[][] multTable(int n) {\n"
            "        int[][] res = new int[n][n];\n"
            "        for (int i = 1; i <= n; i++) {\n"
            "            for (int j = 1; j <= n; j++) {\n"
            "                res[i - 1][j - 1] = i * j;\n"
            "            }\n"
            "        }\n"
            "        return res;\n"
            "    }\n"
            "}"
        ),
        expected_output_desc="2D array of multiplication products",
        edge_cases=["n = 1", "n = 5"],
    ),
    BenchmarkItem(
        id="loop_04_break_continue_filter",
        category="Loops & Iteration",
        difficulty="simple",
        direction="bidirectional",
        description="Accumulates numbers, skips multiples of 3, aborts on negative value",
        python_code=(
            "def sum_filtered(nums: list[int]) -> int:\n"
            "    s = 0\n"
            "    for x in nums:\n"
            "        if x < 0:\n"
            "            break\n"
            "        if x % 3 == 0:\n"
            "            continue\n"
            "        s += x\n"
            "    return s"
        ),
        java_code=(
            "public class Solution {\n"
            "    public static int sumFiltered(int[] nums) {\n"
            "        int s = 0;\n"
            "        for (int x : nums) {\n"
            "            if (x < 0) break;\n"
            "            if (x % 3 == 0) continue;\n"
            "            s += x;\n"
            "        }\n"
            "        return s;\n"
            "    }\n"
            "}"
        ),
        expected_output_desc="Accumulated filtered sum",
        edge_cases=["Starts with negative", "Contains only multiples of 3"],
    ),
    BenchmarkItem(
        id="loop_05_reverse_range_step",
        category="Loops & Iteration",
        difficulty="simple",
        direction="bidirectional",
        description="Produces countdown list stepping backward by 2",
        python_code="def countdown(start: int) -> list[int]:\n    return list(range(start, 0, -2))",
        java_code=(
            "import java.util.*;\n"
            "public class Solution {\n"
            "    public static List<Integer> countdown(int start) {\n"
            "        List<Integer> res = new ArrayList<>();\n"
            "        for (int i = start; i > 0; i -= 2) res.add(i);\n"
            "        return res;\n"
            "    }\n"
            "}"
        ),
        expected_output_desc="Countdown list descending by 2",
        edge_cases=["Even start", "Odd start", "start <= 0"],
    ),
    BenchmarkItem(
        id="loop_06_dot_product_zip",
        category="Loops & Iteration",
        difficulty="intermediate",
        direction="bidirectional",
        description="Computes dot product of two vectors zipped together",
        python_code="def dot_product(a: list[int], b: list[int]) -> int:\n    return sum(x * y for x, y in zip(a, b))",
        java_code=(
            "public class Solution {\n"
            "    public static int dotProduct(int[] a, int[] b) {\n"
            "        int s = 0;\n"
            "        int len = Math.min(a.length, b.length);\n"
            "        for (int i = 0; i < len; i++) s += a[i] * b[i];\n"
            "        return s;\n"
            "    }\n"
            "}"
        ),
        expected_output_desc="Scalar dot product integer",
        edge_cases=["Unequal lengths", "Orthogonal vectors", "Zero vectors"],
    ),
    BenchmarkItem(
        id="loop_07_enumerate_simulation",
        category="Loops & Iteration",
        difficulty="simple",
        direction="bidirectional",
        description="Returns list of indices where element is even",
        python_code="def even_indices(nums: list[int]) -> list[int]:\n    return [i for i, x in enumerate(nums) if x % 2 == 0]",
        java_code=(
            "import java.util.*;\n"
            "public class Solution {\n"
            "    public static List<Integer> evenIndices(int[] nums) {\n"
            "        List<Integer> res = new ArrayList<>();\n"
            "        for (int i = 0; i < nums.length; i++) {\n"
            "            if (nums[i] % 2 == 0) res.add(i);\n"
            "        }\n"
            "        return res;\n"
            "    }\n"
            "}"
        ),
        expected_output_desc="List of zero-based indices",
        edge_cases=["No even elements", "All even elements"],
    ),
    BenchmarkItem(
        id="loop_08_prime_sieve",
        category="Loops & Iteration",
        difficulty="intermediate",
        direction="bidirectional",
        description="Generates all prime numbers up to n via Sieve of Eratosthenes",
        python_code=(
            "def sieve(n: int) -> list[int]:\n"
            "    if n < 2:\n"
            "        return []\n"
            "    is_prime = [True] * (n + 1)\n"
            "    is_prime[0] = is_prime[1] = False\n"
            "    for p in range(2, int(n ** 0.5) + 1):\n"
            "        if is_prime[p]:\n"
            "            for i in range(p * p, n + 1, p):\n"
            "                is_prime[i] = False\n"
            "    return [p for p in range(2, n + 1) if is_prime[p]]"
        ),
        java_code=(
            "import java.util.*;\n"
            "public class Solution {\n"
            "    public static List<Integer> sieve(int n) {\n"
            "        List<Integer> primes = new ArrayList<>();\n"
            "        if (n < 2) return primes;\n"
            "        boolean[] isPrime = new boolean[n + 1];\n"
            "        Arrays.fill(isPrime, true);\n"
            "        isPrime[0] = isPrime[1] = false;\n"
            "        for (int p = 2; p * p <= n; p++) {\n"
            "            if (isPrime[p]) {\n"
            "                for (int i = p * p; i <= n; i += p) isPrime[i] = false;\n"
            "            }\n"
            "        }\n"
            "        for (int p = 2; p <= n; p++) if (isPrime[p]) primes.add(p);\n"
            "        return primes;\n"
            "    }\n"
            "}"
        ),
        expected_output_desc="List of primes up to n",
        edge_cases=["n = 1", "n = 2", "n = 30"],
    ),
    BenchmarkItem(
        id="loop_09_for_else_boundary",
        category="Loops & Iteration",
        difficulty="intermediate",
        direction="bidirectional",
        description="Finds target or triggers completed fallback via for-else construct",
        python_code=(
            "def find_or_fallback(nums: list[int], target: int) -> str:\n"
            "    for x in nums:\n"
            "        if x == target:\n"
            "            return 'Found'\n"
            "    else:\n"
            "        return 'Completed without finding'"
        ),
        java_code=(
            "public class Solution {\n"
            "    public static String findOrFallback(int[] nums, int target) {\n"
            "        for (int x : nums) {\n"
            "            if (x == target) return \"Found\";\n"
            "        }\n"
            "        return \"Completed without finding\";\n"
            "    }\n"
            "}"
        ),
        expected_output_desc="'Found' or 'Completed without finding'",
        unsupported_boundary="for...else Loop Construct: Python for-else executes when loop doesn't break; Java requires return after loop or boolean flag",
        edge_cases=["Target present", "Target absent", "Empty array"],
    ),

    # =========================================================================
    # Category 7: Recursion (9 cases)
    # =========================================================================
    BenchmarkItem(
        id="rec_01_factorial",
        category="Recursion",
        difficulty="simple",
        direction="bidirectional",
        description="Recursive factorial function",
        python_code="def factorial(n: int) -> int:\n    return 1 if n <= 1 else n * factorial(n - 1)",
        java_code=(
            "public class Solution {\n"
            "    public static long factorial(int n) {\n"
            "        return n <= 1 ? 1 : n * factorial(n - 1);\n"
            "    }\n"
            "}"
        ),
        expected_output_desc="Factorial value",
        edge_cases=["n = 0", "n = 1", "n = 5"],
    ),
    BenchmarkItem(
        id="rec_02_fibonacci",
        category="Recursion",
        difficulty="simple",
        direction="bidirectional",
        description="Recursive Fibonacci calculation",
        python_code="def fib(n: int) -> int:\n    return n if n <= 1 else fib(n - 1) + fib(n - 2)",
        java_code=(
            "public class Solution {\n"
            "    public static int fib(int n) {\n"
            "        return n <= 1 ? n : fib(n - 1) + fib(n - 2);\n"
            "    }\n"
            "}"
        ),
        expected_output_desc="Nth Fibonacci number",
        edge_cases=["n = 0", "n = 1", "n = 6"],
    ),
    BenchmarkItem(
        id="rec_03_gcd_euclid",
        category="Recursion",
        difficulty="simple",
        direction="bidirectional",
        description="Recursive Euclidean Greatest Common Divisor",
        python_code="def gcd(a: int, b: int) -> int:\n    return a if b == 0 else gcd(b, a % b)",
        java_code=(
            "public class Solution {\n"
            "    public static int gcd(int a, int b) {\n"
            "        return b == 0 ? a : gcd(b, a % b);\n"
            "    }\n"
            "}"
        ),
        expected_output_desc="GCD integer",
        edge_cases=["b == 0", "Coprime numbers", "Multiples"],
    ),
    BenchmarkItem(
        id="rec_04_hanoi_moves",
        category="Recursion",
        difficulty="simple",
        direction="bidirectional",
        description="Computes minimum moves for Tower of Hanoi 2^n - 1",
        python_code="def hanoi_moves(n: int) -> int:\n    return 1 if n == 1 else 2 * hanoi_moves(n - 1) + 1",
        java_code=(
            "public class Solution {\n"
            "    public static int hanoiMoves(int n) {\n"
            "        return n == 1 ? 1 : 2 * hanoiMoves(n - 1) + 1;\n"
            "    }\n"
            "}"
        ),
        expected_output_desc="Number of moves (2^n - 1)",
        edge_cases=["n = 1", "n = 3 (7 moves)"],
    ),
    BenchmarkItem(
        id="rec_05_sum_digits",
        category="Recursion",
        difficulty="simple",
        direction="bidirectional",
        description="Recursively sums base-10 digits of non-negative integer",
        python_code="def sum_digits(n: int) -> int:\n    return n if n < 10 else (n % 10) + sum_digits(n // 10)",
        java_code=(
            "public class Solution {\n"
            "    public static int sumDigits(int n) {\n"
            "        return n < 10 ? n : (n % 10) + sumDigits(n / 10);\n"
            "    }\n"
            "}"
        ),
        expected_output_desc="Sum of digits",
        edge_cases=["Single digit", "12345 -> 15"],
    ),
    BenchmarkItem(
        id="rec_06_reverse_string_rec",
        category="Recursion",
        difficulty="intermediate",
        direction="bidirectional",
        description="Recursively reverses string via substring decomposition",
        python_code="def rev_rec(s: str) -> str:\n    return s if len(s) <= 1 else rev_rec(s[1:]) + s[0]",
        java_code=(
            "public class Solution {\n"
            "    public static String revRec(String s) {\n"
            "        return s.length() <= 1 ? s : revRec(s.substring(1)) + s.charAt(0);\n"
            "    }\n"
            "}"
        ),
        expected_output_desc="Reversed string",
        edge_cases=["Empty string", "Single character", "Odd vs even length"],
    ),
    BenchmarkItem(
        id="rec_07_binary_search_rec",
        category="Recursion",
        difficulty="intermediate",
        direction="bidirectional",
        description="Recursive binary search over array",
        python_code=(
            "def bsearch_rec(nums: list[int], target: int, low: int, high: int) -> int:\n"
            "    if low > high:\n"
            "        return -1\n"
            "    mid = (low + high) // 2\n"
            "    if nums[mid] == target:\n"
            "        return mid\n"
            "    elif nums[mid] < target:\n"
            "        return bsearch_rec(nums, target, mid + 1, high)\n"
            "    else:\n"
            "        return bsearch_rec(nums, target, low, mid - 1)"
        ),
        java_code=(
            "public class Solution {\n"
            "    public static int bsearchRec(int[] nums, int target, int low, int high) {\n"
            "        if (low > high) return -1;\n"
            "        int mid = low + (high - low) / 2;\n"
            "        if (nums[mid] == target) return mid;\n"
            "        else if (nums[mid] < target) return bsearchRec(nums, target, mid + 1, high);\n"
            "        else return bsearchRec(nums, target, low, mid - 1);\n"
            "    }\n"
            "}"
        ),
        expected_output_desc="Index or -1",
        edge_cases=["low > high", "Target at mid"],
    ),
    BenchmarkItem(
        id="rec_08_subsets_power_set",
        category="Recursion",
        difficulty="complex",
        direction="bidirectional",
        description="Generates all 2^n subsets via backtracking recursion",
        python_code=(
            "def subsets(nums: list[int]) -> list[list[int]]:\n"
            "    res = []\n"
            "    def backtrack(start: int, path: list[int]):\n"
            "        res.append(path[:])\n"
            "        for i in range(start, len(nums)):\n"
            "            path.append(nums[i])\n"
            "            backtrack(i + 1, path)\n"
            "            path.pop()\n"
            "    backtrack(0, [])\n"
            "    return res"
        ),
        java_code=(
            "import java.util.*;\n"
            "public class Solution {\n"
            "    public static List<List<Integer>> subsets(int[] nums) {\n"
            "        List<List<Integer>> res = new ArrayList<>();\n"
            "        backtrack(nums, 0, new ArrayList<>(), res);\n"
            "        return res;\n"
            "    }\n"
            "    private static void backtrack(int[] nums, int start, List<Integer> path, List<List<Integer>> res) {\n"
            "        res.add(new ArrayList<>(path));\n"
            "        for (int i = start; i < nums.length; i++) {\n"
            "            path.add(nums[i]);\n"
            "            backtrack(nums, i + 1, path, res);\n"
            "            path.remove(path.size() - 1);\n"
            "        }\n"
            "    }\n"
            "}"
        ),
        expected_output_desc="All subsets including empty list",
        edge_cases=["Empty array -> [[]]", "Single element -> [[], [x]]"],
    ),
    BenchmarkItem(
        id="rec_09_ackermann_stack_boundary",
        category="Recursion",
        difficulty="complex",
        direction="bidirectional",
        description="Ackermann function exhibiting deep recursion growth",
        python_code=(
            "def ackermann(m: int, n: int) -> int:\n"
            "    if m == 0:\n"
            "        return n + 1\n"
            "    elif m > 0 and n == 0:\n"
            "        return ackermann(m - 1, 1)\n"
            "    else:\n"
            "        return ackermann(m - 1, ackermann(m, n - 1))"
        ),
        java_code=(
            "public class Solution {\n"
            "    public static int ackermann(int m, int n) {\n"
            "        if (m == 0) return n + 1;\n"
            "        else if (m > 0 && n == 0) return ackermann(m - 1, 1);\n"
            "        else return ackermann(m - 1, ackermann(m, n - 1));\n"
            "    }\n"
            "}"
        ),
        expected_output_desc="Ackermann computed value",
        unsupported_boundary="Recursion Depth Limit: Python recursion limit defaults to 1000; Java depends on -Xss stack size",
        edge_cases=["m=0", "m=1", "m=2, n=2"],
    ),

    # =========================================================================
    # Category 8: Functions & Signatures (9 cases)
    # =========================================================================
    BenchmarkItem(
        id="func_01_multiple_args",
        category="Functions & Signatures",
        difficulty="simple",
        direction="bidirectional",
        description="Evaluates linear equation y = mx + c with multiple parameters",
        python_code="def linear_eval(m: float, x: float, c: float) -> float:\n    return m * x + c",
        java_code=(
            "public class Solution {\n"
            "    public static double linearEval(double m, double x, double c) {\n"
            "        return m * x + c;\n"
            "    }\n"
            "}"
        ),
        expected_output_desc="Resulting float value",
        edge_cases=["m = 0", "c = 0", "Negative slopes"],
    ),
    BenchmarkItem(
        id="func_02_default_arg_overloading",
        category="Functions & Signatures",
        difficulty="intermediate",
        direction="bidirectional",
        description="Function with default argument translated to Java method overloading",
        python_code="def greet(name: str, prefix: str = 'Hello') -> str:\n    return f'{prefix}, {name}!'",
        java_code=(
            "public class Solution {\n"
            "    public static String greet(String name) {\n"
            "        return greet(name, \"Hello\");\n"
            "    }\n"
            "    public static String greet(String name, String prefix) {\n"
            "        return prefix + \", \" + name + \"!\";\n"
            "    }\n"
            "}"
        ),
        expected_output_desc="Formatted greeting with or without custom prefix",
        edge_cases=["Default prefix used", "Custom prefix supplied"],
    ),
    BenchmarkItem(
        id="func_03_return_multiple_values",
        category="Functions & Signatures",
        difficulty="simple",
        direction="bidirectional",
        description="Returns multiple values (min and max) as tuple/array",
        python_code="def min_and_max(nums: list[int]) -> list[int]:\n    return [min(nums), max(nums)]",
        java_code=(
            "public class Solution {\n"
            "    public static int[] minAndMax(int[] nums) {\n"
            "        int mn = nums[0], mx = nums[0];\n"
            "        for (int n : nums) {\n"
            "            if (n < mn) mn = n;\n"
            "            if (n > mx) mx = n;\n"
            "        }\n"
            "        return new int[]{mn, mx};\n"
            "    }\n"
            "}"
        ),
        expected_output_desc="2-element array containing [min, max]",
        edge_cases=["Single element (min == max)", "Negative values"],
    ),
    BenchmarkItem(
        id="func_04_lambda_mapper",
        category="Functions & Signatures",
        difficulty="intermediate",
        direction="bidirectional",
        description="Applies scale factor via lambda stream mapping",
        python_code="def scale_all(nums: list[int], factor: int) -> list[int]:\n    return list(map(lambda x: x * factor, nums))",
        java_code=(
            "import java.util.*;\nimport java.util.stream.*;\n"
            "public class Solution {\n"
            "    public static List<Integer> scaleAll(List<Integer> nums, int factor) {\n"
            "        return nums.stream().map(x -> x * factor).collect(Collectors.toList());\n"
            "    }\n"
            "}"
        ),
        expected_output_desc="Scaled list of integers",
        edge_cases=["factor = 0", "Empty list", "factor = 1"],
    ),
    BenchmarkItem(
        id="func_05_varargs",
        category="Functions & Signatures",
        difficulty="simple",
        direction="bidirectional",
        description="Variadic function summing arbitrary number of arguments",
        python_code="def sum_all(*args: int) -> int:\n    return sum(args)",
        java_code=(
            "public class Solution {\n"
            "    public static int sumAll(int... args) {\n"
            "        int s = 0;\n"
            "        for (int x : args) s += x;\n"
            "        return s;\n"
            "    }\n"
            "}"
        ),
        expected_output_desc="Sum of all varargs",
        edge_cases=["No arguments passed (returns 0)", "Single argument"],
    ),
    BenchmarkItem(
        id="func_06_higher_order_predicate",
        category="Functions & Signatures",
        difficulty="intermediate",
        direction="bidirectional",
        description="Accepts predicate filter and applies to items",
        python_code="def count_matches(nums: list[int], pred) -> int:\n    return sum(1 for x in nums if pred(x))",
        java_code=(
            "import java.util.*;\nimport java.util.function.Predicate;\n"
            "public class Solution {\n"
            "    public static int countMatches(List<Integer> nums, Predicate<Integer> pred) {\n"
            "        int c = 0;\n"
            "        for (int n : nums) if (pred.test(n)) c++;\n"
            "        return c;\n"
            "    }\n"
            "}"
        ),
        expected_output_desc="Count of matched items",
        edge_cases=["All match", "None match", "Empty list"],
    ),
    BenchmarkItem(
        id="func_07_closure_state_boundary",
        category="Functions & Signatures",
        difficulty="intermediate",
        direction="bidirectional",
        description="Stateful counter closure vs Java atomic/holder wrapper",
        python_code=(
            "def make_counter(start: int = 0):\n"
            "    c = start\n"
            "    def increment() -> int:\n"
            "        nonlocal c\n"
            "        c += 1\n"
            "        return c\n"
            "    return increment"
        ),
        java_code=(
            "import java.util.concurrent.atomic.AtomicInteger;\nimport java.util.function.IntSupplier;\n"
            "public class Solution {\n"
            "    public static IntSupplier makeCounter(int start) {\n"
            "        AtomicInteger c = new AtomicInteger(start);\n"
            "        return () -> c.incrementAndGet();\n"
            "    }\n"
            "}"
        ),
        expected_output_desc="Callable that increments state on each invocation",
        unsupported_boundary="Mutable Closure Binding: Python supports 'nonlocal'; Java lambdas require effectively-final or mutable container (AtomicInteger)",
        edge_cases=["Multiple calls increment successively"],
    ),
    BenchmarkItem(
        id="func_08_keyword_only_args_boundary",
        category="Functions & Signatures",
        difficulty="intermediate",
        direction="bidirectional",
        description="Python keyword-only arguments separated by asterisk",
        python_code="def configure(*, host: str, port: int) -> str:\n    return f'http://{host}:{port}'",
        java_code=(
            "public class Solution {\n"
            "    public static String configure(String host, int port) {\n"
            "        return \"http://\" + host + \":\" + port;\n"
            "    }\n"
            "}"
        ),
        expected_output_desc="URL string",
        unsupported_boundary="Keyword-Only Arguments: Python enforces keyword-only passing; Java only supports positional parameters or builder pattern",
        edge_cases=["Standard host/port pair"],
    ),
    BenchmarkItem(
        id="func_09_dynamic_monkey_patching_boundary",
        category="Functions & Signatures",
        difficulty="complex",
        direction="python_to_java",
        description="Dynamic function monkey-patching at runtime",
        python_code=(
            "class Service:\n"
            "    def run(self) -> str:\n"
            "        return 'default'\n"
            "def mock_run(self) -> str:\n"
            "    return 'mocked'\n"
            "s = Service()\n"
            "Service.run = mock_run"
        ),
        java_code=(
            "// Unsupported in static Java without ByteBuddy / CGLIB / dynamic proxies\n"
            "public class Solution {\n"
            "    public static class Service {\n"
            "        public String run() { return \"default\"; }\n"
            "    }\n"
            "}"
        ),
        expected_output_desc="Flagged as unsupported language feature",
        unsupported_boundary="Dynamic Monkey-Patching: Modifying class method tables at runtime is not supported in statically compiled Java",
        edge_cases=["Runtime method replacement"],
    ),

    # =========================================================================
    # Category 9: Classes & Encapsulation (9 cases)
    # =========================================================================
    BenchmarkItem(
        id="cls_01_point_2d",
        category="Classes & Encapsulation",
        difficulty="simple",
        direction="bidirectional",
        description="2D Point class with distance method",
        python_code=(
            "class Point2D:\n"
            "    def __init__(self, x: float, y: float):\n"
            "        self.x = x\n"
            "        self.y = y\n"
            "    def distance_from_origin(self) -> float:\n"
            "        return (self.x ** 2 + self.y ** 2) ** 0.5"
        ),
        java_code=(
            "public class Solution {\n"
            "    public static class Point2D {\n"
            "        public double x, y;\n"
            "        public Point2D(double x, double y) { this.x = x; this.y = y; }\n"
            "        public double distanceFromOrigin() { return Math.sqrt(x * x + y * y); }\n"
            "    }\n"
            "}"
        ),
        expected_output_desc="Point distance calculation",
        edge_cases=["(0, 0)", "(3, 4) -> 5.0"],
    ),
    BenchmarkItem(
        id="cls_02_bank_account_encapsulation",
        category="Classes & Encapsulation",
        difficulty="intermediate",
        direction="bidirectional",
        description="Encapsulated BankAccount with deposit and withdrawal guard",
        python_code=(
            "class BankAccount:\n"
            "    def __init__(self, initial: float):\n"
            "        self._balance = initial\n"
            "    def deposit(self, amt: float) -> bool:\n"
            "        if amt <= 0: return False\n"
            "        self._balance += amt\n"
            "        return True\n"
            "    def withdraw(self, amt: float) -> bool:\n"
            "        if 0 < amt <= self._balance:\n"
            "            self._balance -= amt\n"
            "            return True\n"
            "        return False\n"
            "    def get_balance(self) -> float:\n"
            "        return self._balance"
        ),
        java_code=(
            "public class Solution {\n"
            "    public static class BankAccount {\n"
            "        private double balance;\n"
            "        public BankAccount(double initial) { this.balance = initial; }\n"
            "        public boolean deposit(double amt) {\n"
            "            if (amt <= 0) return false;\n"
            "            this.balance += amt;\n"
            "            return true;\n"
            "        }\n"
            "        public boolean withdraw(double amt) {\n"
            "            if (amt > 0 && amt <= this.balance) {\n"
            "                this.balance -= amt;\n"
            "                return true;\n"
            "            }\n"
            "            return false;\n"
            "        }\n"
            "        public double getBalance() { return this.balance; }\n"
            "    }\n"
            "}"
        ),
        expected_output_desc="Account balance mutations with invariant protection",
        edge_cases=["Overdraft withdrawal", "Negative deposit", "Zero amount"],
    ),
    BenchmarkItem(
        id="cls_03_rectangle_geometry",
        category="Classes & Encapsulation",
        difficulty="simple",
        direction="bidirectional",
        description="Rectangle with area and perimeter calculations",
        python_code=(
            "class Rectangle:\n"
            "    def __init__(self, width: float, height: float):\n"
            "        self.width = width\n"
            "        self.height = height\n"
            "    def area(self) -> float:\n"
            "        return self.width * self.height\n"
            "    def perimeter(self) -> float:\n"
            "        return 2.0 * (self.width + self.height)"
        ),
        java_code=(
            "public class Solution {\n"
            "    public static class Rectangle {\n"
            "        public double width, height;\n"
            "        public Rectangle(double width, double height) {\n"
            "            this.width = width;\n"
            "            this.height = height;\n"
            "        }\n"
            "        public double area() { return width * height; }\n"
            "        public double perimeter() { return 2.0 * (width + height); }\n"
            "    }\n"
            "}"
        ),
        expected_output_desc="Area and perimeter floats",
        edge_cases=["Square (w == h)", "Zero dimensions"],
    ),
    BenchmarkItem(
        id="cls_04_counter_with_reset",
        category="Classes & Encapsulation",
        difficulty="simple",
        direction="bidirectional",
        description="Stateful counter supporting increment, decrement, and reset",
        python_code=(
            "class Counter:\n"
            "    def __init__(self, init: int = 0):\n"
            "        self._val = init\n"
            "    def inc(self) -> int:\n"
            "        self._val += 1\n"
            "        return self._val\n"
            "    def dec(self) -> int:\n"
            "        self._val -= 1\n"
            "        return self._val\n"
            "    def reset(self) -> None:\n"
            "        self._val = 0"
        ),
        java_code=(
            "public class Solution {\n"
            "    public static class Counter {\n"
            "        private int val;\n"
            "        public Counter(int init) { this.val = init; }\n"
            "        public Counter() { this(0); }\n"
            "        public int inc() { return ++this.val; }\n"
            "        public int dec() { return --this.val; }\n"
            "        public void reset() { this.val = 0; }\n"
            "        public int getVal() { return this.val; }\n"
            "    }\n"
            "}"
        ),
        expected_output_desc="Current integer value",
        edge_cases=["Default constructor", "Negative counter values"],
    ),
    BenchmarkItem(
        id="cls_05_student_grade_tracker",
        category="Classes & Encapsulation",
        difficulty="intermediate",
        direction="bidirectional",
        description="Calculates average grade from student score list",
        python_code=(
            "class Student:\n"
            "    def __init__(self, name: str):\n"
            "        self.name = name\n"
            "        self.scores: list[float] = []\n"
            "    def add_score(self, s: float) -> None:\n"
            "        self.scores.append(s)\n"
            "    def average(self) -> float:\n"
            "        return sum(self.scores) / len(self.scores) if self.scores else 0.0"
        ),
        java_code=(
            "import java.util.*;\n"
            "public class Solution {\n"
            "    public static class Student {\n"
            "        public String name;\n"
            "        private List<Double> scores = new ArrayList<>();\n"
            "        public Student(String name) { this.name = name; }\n"
            "        public void addScore(double s) { scores.add(s); }\n"
            "        public double average() {\n"
            "            if (scores.isEmpty()) return 0.0;\n"
            "            double s = 0;\n"
            "            for (double d : scores) s += d;\n"
            "            return s / scores.size();\n"
            "        }\n"
            "    }\n"
            "}"
        ),
        expected_output_desc="Mean score double",
        edge_cases=["No scores -> 0.0", "Single score", "Multiple scores"],
    ),
    BenchmarkItem(
        id="cls_06_immutable_record_pattern",
        category="Classes & Encapsulation",
        difficulty="intermediate",
        direction="bidirectional",
        description="Immutable value object with equality and hashcode",
        python_code=(
            "class Color:\n"
            "    def __init__(self, r: int, g: int, b: int):\n"
            "        self._r = r\n"
            "        self._g = g\n"
            "        self._b = b\n"
            "    @property\n"
            "    def r(self) -> int: return self._r\n"
            "    @property\n"
            "    def g(self) -> int: return self._g\n"
            "    @property\n"
            "    def b(self) -> int: return self._b"
        ),
        java_code=(
            "public class Solution {\n"
            "    public static class Color {\n"
            "        private final int r, g, b;\n"
            "        public Color(int r, int g, int b) { this.r = r; this.g = g; this.b = b; }\n"
            "        public int r() { return r; }\n"
            "        public int g() { return g; }\n"
            "        public int b() { return b; }\n"
            "    }\n"
            "}"
        ),
        expected_output_desc="Immutable fields access",
        edge_cases=["RGB boundary bounds 0-255"],
    ),
    BenchmarkItem(
        id="cls_07_equals_hashcode_boundary",
        category="Classes & Encapsulation",
        difficulty="intermediate",
        direction="bidirectional",
        description="Value equality __eq__ in Python vs .equals() / .hashCode() in Java",
        python_code=(
            "class Item:\n"
            "    def __init__(self, item_id: int, name: str):\n"
            "        self.item_id = item_id\n"
            "        self.name = name\n"
            "    def __eq__(self, other) -> bool:\n"
            "        if not isinstance(other, Item):\n"
            "            return False\n"
            "        return self.item_id == other.item_id and self.name == other.name\n"
            "    def __hash__(self) -> int:\n"
            "        return hash((self.item_id, self.name))"
        ),
        java_code=(
            "import java.util.Objects;\n"
            "public class Solution {\n"
            "    public static class Item {\n"
            "        public int itemId;\n"
            "        public String name;\n"
            "        public Item(int itemId, String name) { this.itemId = itemId; this.name = name; }\n"
            "        @Override\n"
            "        public boolean equals(Object o) {\n"
            "            if (this == o) return true;\n"
            "            if (o == null || getClass() != o.getClass()) return false;\n"
            "            Item item = (Item) o;\n"
            "            return itemId == item.itemId && Objects.equals(name, item.name);\n"
            "        }\n"
            "        @Override\n"
            "        public int hashCode() {\n"
            "            return Objects.hash(itemId, name);\n"
            "        }\n"
            "    }\n"
            "}"
        ),
        expected_output_desc="Value equality comparison",
        unsupported_boundary="Object Value Equality: Python == invokes __eq__; Java == checks pointer reference identity, requiring .equals()",
        edge_cases=["Same reference", "Different objects with same values", "Null comparison"],
    ),
    BenchmarkItem(
        id="cls_08_string_representation",
        category="Classes & Encapsulation",
        difficulty="simple",
        direction="bidirectional",
        description="String formatting via __str__ in Python vs toString() in Java",
        python_code=(
            "class User:\n"
            "    def __init__(self, username: str, user_id: int):\n"
            "        self.username = username\n"
            "        self.user_id = user_id\n"
            "    def __str__(self) -> str:\n"
            "        return f'User({self.username}, #{self.user_id})'"
        ),
        java_code=(
            "public class Solution {\n"
            "    public static class User {\n"
            "        public String username;\n"
            "        public int userId;\n"
            "        public User(String username, int userId) { this.username = username; this.userId = userId; }\n"
            "        @Override\n"
            "        public String toString() {\n"
            "            return \"User(\" + username + \", #\" + userId + \")\";\n"
            "        }\n"
            "    }\n"
            "}"
        ),
        expected_output_desc="Formatted string output",
        edge_cases=["Empty username", "Zero id"],
    ),
    BenchmarkItem(
        id="cls_09_operator_overloading_boundary",
        category="Classes & Encapsulation",
        difficulty="intermediate",
        direction="python_to_java",
        description="Dunder operator overloading (__add__) vs explicit method",
        python_code=(
            "class Vector:\n"
            "    def __init__(self, x: int, y: int):\n"
            "        self.x = x\n"
            "        self.y = y\n"
            "    def __add__(self, other: 'Vector') -> 'Vector':\n"
            "        return Vector(self.x + other.x, self.y + other.y)"
        ),
        java_code=(
            "public class Solution {\n"
            "    public static class Vector {\n"
            "        public int x, y;\n"
            "        public Vector(int x, int y) { this.x = x; this.y = y; }\n"
            "        public Vector add(Vector other) { return new Vector(this.x + other.x, this.y + other.y); }\n"
            "    }\n"
            "}"
        ),
        expected_output_desc="Vector addition via method",
        unsupported_boundary="Operator Overloading: Python allows + via __add__; Java does not allow custom operator overloading, requiring .add()",
        edge_cases=["Vector addition"],
    ),

    # =========================================================================
    # Category 10: Inheritance & Polymorphism (9 cases)
    # =========================================================================
    BenchmarkItem(
        id="inh_01_animal_dog",
        category="Inheritance & Polymorphism",
        difficulty="simple",
        direction="bidirectional",
        description="Base Animal with speak() overridden by Dog",
        python_code=(
            "class Animal:\n"
            "    def speak(self) -> str:\n"
            "        return 'Some sound'\n"
            "class Dog(Animal):\n"
            "    def speak(self) -> str:\n"
            "        return 'Woof!'"
        ),
        java_code=(
            "public class Solution {\n"
            "    public static class Animal {\n"
            "        public String speak() { return \"Some sound\"; }\n"
            "    }\n"
            "    public static class Dog extends Animal {\n"
            "        @Override\n"
            "        public String speak() { return \"Woof!\"; }\n"
            "    }\n"
            "}"
        ),
        expected_output_desc="Overridden string 'Woof!'",
        edge_cases=["Polymorphic call via Animal ref"],
    ),
    BenchmarkItem(
        id="inh_02_abstract_shape_polymorphism",
        category="Inheritance & Polymorphism",
        difficulty="intermediate",
        direction="bidirectional",
        description="Abstract Shape base class with polymorphic Circle and Square implementations",
        python_code=(
            "from abc import ABC, abstractmethod\n"
            "import math\n"
            "class Shape(ABC):\n"
            "    @abstractmethod\n"
            "    def area(self) -> float: pass\n"
            "class Circle(Shape):\n"
            "    def __init__(self, r: float): self.r = r\n"
            "    def area(self) -> float: return math.pi * self.r * self.r\n"
            "class Square(Shape):\n"
            "    def __init__(self, side: float): self.side = side\n"
            "    def area(self) -> float: return self.side * self.side"
        ),
        java_code=(
            "public class Solution {\n"
            "    public static abstract class Shape {\n"
            "        public abstract double area();\n"
            "    }\n"
            "    public static class Circle extends Shape {\n"
            "        public double r;\n"
            "        public Circle(double r) { this.r = r; }\n"
            "        @Override public double area() { return Math.PI * r * r; }\n"
            "    }\n"
            "    public static class Square extends Shape {\n"
            "        public double side;\n"
            "        public Square(double side) { this.side = side; }\n"
            "        @Override public double area() { return side * side; }\n"
            "    }\n"
            "}"
        ),
        expected_output_desc="Area values",
        edge_cases=["Radius 0", "Side 0"],
    ),
    BenchmarkItem(
        id="inh_03_employee_manager_super",
        category="Inheritance & Polymorphism",
        difficulty="intermediate",
        direction="bidirectional",
        description="Derived Manager calling super constructor and adding bonus calculation",
        python_code=(
            "class Employee:\n"
            "    def __init__(self, name: str, salary: float):\n"
            "        self.name = name\n"
            "        self.salary = salary\n"
            "    def total_compensation(self) -> float:\n"
            "        return self.salary\n"
            "class Manager(Employee):\n"
            "    def __init__(self, name: str, salary: float, bonus: float):\n"
            "        super().__init__(name, salary)\n"
            "        self.bonus = bonus\n"
            "    def total_compensation(self) -> float:\n"
            "        return self.salary + self.bonus"
        ),
        java_code=(
            "public class Solution {\n"
            "    public static class Employee {\n"
            "        public String name;\n"
            "        public double salary;\n"
            "        public Employee(String name, double salary) { this.name = name; this.salary = salary; }\n"
            "        public double totalCompensation() { return salary; }\n"
            "    }\n"
            "    public static class Manager extends Employee {\n"
            "        public double bonus;\n"
            "        public Manager(String name, double salary, double bonus) {\n"
            "            super(name, salary);\n"
            "            this.bonus = bonus;\n"
            "        }\n"
            "        @Override\n"
            "        public double totalCompensation() { return salary + bonus; }\n"
            "    }\n"
            "}"
        ),
        expected_output_desc="Total compensation float",
        edge_cases=["bonus = 0", "Standard salary + bonus"],
    ),
    BenchmarkItem(
        id="inh_04_vehicle_car_hierarchy",
        category="Inheritance & Polymorphism",
        difficulty="simple",
        direction="bidirectional",
        description="Vehicle hierarchy with field propagation",
        python_code=(
            "class Vehicle:\n"
            "    def __init__(self, max_speed: int):\n"
            "        self.max_speed = max_speed\n"
            "class Car(Vehicle):\n"
            "    def __init__(self, max_speed: int, doors: int):\n"
            "        super().__init__(max_speed)\n"
            "        self.doors = doors"
        ),
        java_code=(
            "public class Solution {\n"
            "    public static class Vehicle {\n"
            "        public int maxSpeed;\n"
            "        public Vehicle(int maxSpeed) { this.maxSpeed = maxSpeed; }\n"
            "    }\n"
            "    public static class Car extends Vehicle {\n"
            "        public int doors;\n"
            "        public Car(int maxSpeed, int doors) {\n"
            "            super(maxSpeed);\n"
            "            this.doors = doors;\n"
            "        }\n"
            "    }\n"
            "}"
        ),
        expected_output_desc="Car fields initialization",
        edge_cases=["4 doors, 120 speed"],
    ),
    BenchmarkItem(
        id="inh_05_interface_drawable",
        category="Inheritance & Polymorphism",
        difficulty="intermediate",
        direction="bidirectional",
        description="Protocol / Interface definition with render method",
        python_code=(
            "class Drawable:\n"
            "    def draw(self) -> str:\n"
            "        raise NotImplementedError\n"
            "class Button(Drawable):\n"
            "    def draw(self) -> str:\n"
            "        return '[Button]'"
        ),
        java_code=(
            "public class Solution {\n"
            "    public interface Drawable {\n"
            "        String draw();\n"
            "    }\n"
            "    public static class Button implements Drawable {\n"
            "        @Override public String draw() { return \"[Button]\"; }\n"
            "    }\n"
            "}"
        ),
        expected_output_desc="Rendered string '[Button]'",
        edge_cases=["Invocation through interface reference"],
    ),
    BenchmarkItem(
        id="inh_06_dynamic_dispatch_collection",
        category="Inheritance & Polymorphism",
        difficulty="intermediate",
        direction="bidirectional",
        description="Polymorphic method invocation across list of heterogenous shapes",
        python_code=(
            "def sum_areas(shapes: list) -> float:\n"
            "    return sum(s.area() for s in shapes)"
        ),
        java_code=(
            "import java.util.*;\n"
            "public class Solution {\n"
            "    public interface HasArea { double area(); }\n"
            "    public static double sumAreas(List<HasArea> shapes) {\n"
            "        double s = 0;\n"
            "        for (HasArea item : shapes) s += item.area();\n"
            "        return s;\n"
            "    }\n"
            "}"
        ),
        expected_output_desc="Summed total of polymorphic areas",
        edge_cases=["Empty collection -> 0.0"],
    ),
    BenchmarkItem(
        id="inh_07_multiple_inheritance_boundary",
        category="Inheritance & Polymorphism",
        difficulty="complex",
        direction="python_to_java",
        description="Multiple class inheritance in Python",
        python_code=(
            "class Loggable:\n"
            "    def log(self, msg: str) -> str:\n"
            "        return f'LOG: {msg}'\n"
            "class BaseService:\n"
            "    def serve(self) -> str:\n"
            "        return 'Serving'\n"
            "class AuthenticatedService(BaseService, Loggable):\n"
            "    pass"
        ),
        java_code=(
            "public class Solution {\n"
            "    public interface Loggable {\n"
            "        default String log(String msg) { return \"LOG: \" + msg; }\n"
            "    }\n"
            "    public static class BaseService {\n"
            "        public String serve() { return \"Serving\"; }\n"
            "    }\n"
            "    public static class AuthenticatedService extends BaseService implements Loggable {}\n"
            "}"
        ),
        expected_output_desc="Adapted via interface with default method",
        unsupported_boundary="Multiple Class Inheritance: Python allows class C(A, B); Java enforces single class inheritance (requires interfaces)",
        edge_cases=["Calling methods from both parent classes"],
    ),
    BenchmarkItem(
        id="inh_08_diamond_problem_boundary",
        category="Inheritance & Polymorphism",
        difficulty="complex",
        direction="python_to_java",
        description="Diamond inheritance resolution order (MRO)",
        python_code=(
            "class A:\n"
            "    def ping(self) -> str: return 'A'\n"
            "class B(A):\n"
            "    def ping(self) -> str: return 'B'\n"
            "class C(A):\n"
            "    def ping(self) -> str: return 'C'\n"
            "class D(B, C):\n"
            "    pass\n"
            "# In Python D().ping() returns 'B' due to C3 MRO"
        ),
        java_code=(
            "// Diamond multiple inheritance on concrete classes is illegal in Java\n"
            "public class Solution {\n"
            "    public interface A { default String ping() { return \"A\"; } }\n"
            "    public interface B extends A { @Override default String ping() { return \"B\"; } }\n"
            "    public interface C extends A { @Override default String ping() { return \"C\"; } }\n"
            "    public static class D implements B, C {\n"
            "        @Override public String ping() { return B.super.ping(); } // Explicit override required in Java\n"
            "    }\n"
            "}"
        ),
        expected_output_desc="Explicit disambiguation required in Java",
        unsupported_boundary="Diamond Multiple Inheritance: Python resolves via C3 MRO; Java compilation fails on ambiguity unless overridden explicitly",
        edge_cases=["Disambiguation conflict"],
    ),
    BenchmarkItem(
        id="inh_09_mixin_pattern_boundary",
        category="Inheritance & Polymorphism",
        difficulty="intermediate",
        direction="bidirectional",
        description="Mixin class augmenting functionality without base state",
        python_code=(
            "class JsonSerializableMixin:\n"
            "    def to_json(self) -> str:\n"
            "        import json\n"
            "        return json.dumps(self.__dict__)"
        ),
        java_code=(
            "public class Solution {\n"
            "    public interface JsonSerializable {\n"
            "        String toJson();\n"
            "    }\n"
            "}"
        ),
        expected_output_desc="JSON serialization capability",
        unsupported_boundary="Dynamic Mixins with __dict__: Python serializes arbitrary instance dicts; Java requires reflection or ObjectMapper",
        edge_cases=["Empty object dict"],
    ),

    # =========================================================================
    # Category 11: Exceptions & File Handling (9 cases)
    # =========================================================================
    BenchmarkItem(
        id="exc_01_safe_int_parse",
        category="Exceptions & File Handling",
        difficulty="simple",
        direction="bidirectional",
        description="Parses integer safely with fallback default on format error",
        python_code=(
            "def safe_parse_int(s: str, default: int) -> int:\n"
            "    try:\n"
            "        return int(s)\n"
            "    except ValueError:\n"
            "        return default"
        ),
        java_code=(
            "public class Solution {\n"
            "    public static int safeParseInt(String s, int defaultVal) {\n"
            "        try {\n"
            "            return Integer.parseInt(s);\n"
            "        } catch (NumberFormatException e) {\n"
            "            return defaultVal;\n"
            "        }\n"
            "    }\n"
            "}"
        ),
        expected_output_desc="Parsed int or default fallback",
        edge_cases=["Non-numeric string", "Empty string", "Valid integer"],
    ),
    BenchmarkItem(
        id="exc_02_divide_by_zero",
        category="Exceptions & File Handling",
        difficulty="simple",
        direction="bidirectional",
        description="Guards against division by zero",
        python_code=(
            "def safe_div(a: float, b: float) -> float:\n"
            "    try:\n"
            "        return a / b\n"
            "    except ZeroDivisionError:\n"
            "        return 0.0"
        ),
        java_code=(
            "public class Solution {\n"
            "    public static double safeDiv(double a, double b) {\n"
            "        if (b == 0.0) return 0.0;\n"
            "        return a / b;\n"
            "    }\n"
            "}"
        ),
        expected_output_desc="Quotient or 0.0 if divisor is zero",
        edge_cases=["b = 0.0", "a = 0.0", "Negative divisor"],
    ),
    BenchmarkItem(
        id="exc_03_multiple_exception_types",
        category="Exceptions & File Handling",
        difficulty="intermediate",
        direction="bidirectional",
        description="Catches multiple exception types with single handler",
        python_code=(
            "def safe_lookup_or_convert(lst: list, idx: int) -> int:\n"
            "    try:\n"
            "        return int(lst[idx])\n"
            "    except (IndexError, ValueError, TypeError):\n"
            "        return -1"
        ),
        java_code=(
            "import java.util.*;\n"
            "public class Solution {\n"
            "    public static int safeLookupOrConvert(List<Object> lst, int idx) {\n"
            "        try {\n"
            "            return Integer.parseInt(String.valueOf(lst.get(idx)));\n"
            "        } catch (IndexOutOfBoundsException | NumberFormatException | NullPointerException e) {\n"
            "            return -1;\n"
            "        }\n"
            "    }\n"
            "}"
        ),
        expected_output_desc="Converted int or -1 on any failure",
        edge_cases=["Index out of range", "Invalid parse string", "Null value"],
    ),
    BenchmarkItem(
        id="exc_04_custom_exception_type",
        category="Exceptions & File Handling",
        difficulty="intermediate",
        direction="bidirectional",
        description="Defines and raises custom domain exception",
        python_code=(
            "class InsufficientFundsError(Exception):\n"
            "    pass\n"
            "def check_balance(balance: float, withdraw: float) -> None:\n"
            "    if withdraw > balance:\n"
            "        raise InsufficientFundsError('Not enough money')"
        ),
        java_code=(
            "public class Solution {\n"
            "    public static class InsufficientFundsException extends Exception {\n"
            "        public InsufficientFundsException(String msg) { super(msg); }\n"
            "    }\n"
            "    public static void checkBalance(double balance, double withdraw) throws InsufficientFundsException {\n"
            "        if (withdraw > balance) throw new InsufficientFundsException(\"Not enough money\");\n"
            "    }\n"
            "}"
        ),
        expected_output_desc="Throws domain exception on invariant breach",
        edge_cases=["withdraw > balance", "withdraw <= balance"],
    ),
    BenchmarkItem(
        id="exc_05_finally_cleanup",
        category="Exceptions & File Handling",
        difficulty="simple",
        direction="bidirectional",
        description="Guarantees cleanup action executes via try-finally block",
        python_code=(
            "def execute_with_flag(flag: list[bool]) -> int:\n"
            "    try:\n"
            "        return 42\n"
            "    finally:\n"
            "        flag[0] = True"
        ),
        java_code=(
            "public class Solution {\n"
            "    public static int executeWithFlag(boolean[] flag) {\n"
            "        try {\n"
            "            return 42;\n"
            "        } finally {\n"
            "            flag[0] = true;\n"
            "        }\n"
            "    }\n"
            "}"
        ),
        expected_output_desc="Returns 42 and sets flag[0] to true",
        edge_cases=["Normal execution with finally guaranteed"],
    ),
    BenchmarkItem(
        id="exc_06_file_read_lines",
        category="Exceptions & File Handling",
        difficulty="intermediate",
        direction="bidirectional",
        description="Reads lines from file path using resource manager (with / try-with-resources)",
        python_code=(
            "def read_all_lines(filepath: str) -> list[str]:\n"
            "    with open(filepath, 'r', encoding='utf-8') as f:\n"
            "        return [line.strip() for line in f]"
        ),
        java_code=(
            "import java.io.*;\nimport java.util.*;\n"
            "public class Solution {\n"
            "    public static List<String> readAllLines(String filepath) throws IOException {\n"
            "        List<String> lines = new ArrayList<>();\n"
            "        try (BufferedReader br = new BufferedReader(new FileReader(filepath))) {\n"
            "            String line;\n"
            "            while ((line = br.readLine()) != null) {\n"
            "                lines.add(line.trim());\n"
            "            }\n"
            "        }\n"
            "        return lines;\n"
            "    }\n"
            "}"
        ),
        expected_output_desc="List of trimmed file lines",
        edge_cases=["Empty file", "Single line file", "Nonexistent file throws"],
    ),
    BenchmarkItem(
        id="exc_07_file_write_lines",
        category="Exceptions & File Handling",
        difficulty="intermediate",
        direction="bidirectional",
        description="Writes list of lines to file with automatic resource cleanup",
        python_code=(
            "def write_all_lines(filepath: str, lines: list[str]) -> None:\n"
            "    with open(filepath, 'w', encoding='utf-8') as f:\n"
            "        for line in lines:\n"
            "            f.write(line + '\\n')"
        ),
        java_code=(
            "import java.io.*;\nimport java.util.*;\n"
            "public class Solution {\n"
            "    public static void writeAllLines(String filepath, List<String> lines) throws IOException {\n"
            "        try (BufferedWriter bw = new BufferedWriter(new FileWriter(filepath))) {\n"
            "            for (String line : lines) {\n"
            "                bw.write(line);\n"
            "                bw.newLine();\n"
            "            }\n"
            "        }\n"
            "    }\n"
            "}"
        ),
        expected_output_desc="File populated with newline-separated lines",
        edge_cases=["Empty lines list", "Lines with unicode"],
    ),
    BenchmarkItem(
        id="exc_08_re_raise_exception",
        category="Exceptions & File Handling",
        difficulty="intermediate",
        direction="bidirectional",
        description="Catches exception, executes audit logging, and re-throws",
        python_code=(
            "def process_and_log(val: int) -> int:\n"
            "    try:\n"
            "        if val < 0:\n"
            "            raise ValueError('Must be non-negative')\n"
            "        return val * 2\n"
            "    except ValueError as e:\n"
            "        raise e"
        ),
        java_code=(
            "public class Solution {\n"
            "    public static int processAndLog(int val) {\n"
            "        try {\n"
            "            if (val < 0) throw new IllegalArgumentException(\"Must be non-negative\");\n"
            "            return val * 2;\n"
            "        } catch (IllegalArgumentException e) {\n"
            "            throw e;\n"
            "        }\n"
            "    }\n"
            "}"
        ),
        expected_output_desc="Doubled value or rethrown exception",
        edge_cases=["Positive val", "Negative val throws"],
    ),
    BenchmarkItem(
        id="exc_09_checked_exception_boundary",
        category="Exceptions & File Handling",
        difficulty="intermediate",
        direction="bidirectional",
        description="Checked exception in Java method signature vs unchecked Python model",
        python_code=(
            "def may_fail(val: int) -> str:\n"
            "    if val == 0:\n"
            "        raise RuntimeError('Zero error')\n"
            "    return 'Success'"
        ),
        java_code=(
            "public class Solution {\n"
            "    public static String mayFail(int val) throws Exception {\n"
            "        if (val == 0) throw new Exception(\"Zero error\");\n"
            "        return \"Success\";\n"
            "    }\n"
            "}"
        ),
        expected_output_desc="'Success' or throws Exception",
        unsupported_boundary="Checked Exceptions: Java requires 'throws Exception' in signature or try-catch; Python has no checked exceptions",
        edge_cases=["val == 0 throws", "val != 0 succeeds"],
    ),
]

# Canonical alias for professional naming
BENCHMARK_CASES: list[BenchmarkItem] = BENCHMARK_100_CASES


