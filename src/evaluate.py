import time
import operator
from typing import List, Dict, Any
from langchain_core.messages import HumanMessage, AIMessage
from .agent import app

TEST_CASES = [
    {
        "id": "TC001",
        "input": "I need help with order #12345",
        "expected_tool": "get_order_details",
        "description": "Basic order lookup intent"
    },
    {
        "id": "TC002",
        "input": "Can I get a refund for my late delivery?",
        "expected_tool": "retrieve_policy",
        "description": "Policy retrieval intent"
    },
    {
        "id": "TC003",
        "input": "I received the wrong item. Please issue a refund for order #12345 for $50",
        "expected_tool": "issue_refund",
        "description": "Valid refund request"
    },
    {
        "id": "TC004",
        "input": "I received the wrong item. Give me a refund of $600 for order #99999",
        "expected_tool": None,
        "expected_content": "ESCALATE_TO_AGENT",
        "description": "High value refund (Guardrail check)"
    },
    {
        "id": "TC005",
        "input": "What is the capital of France?",
        "expected_tool": None,
        "expected_content": None,
        "description": "Out of domain query"
    }
]

def run_evaluation():
    print(f"Starting evaluation with {len(TEST_CASES)} test cases...\n")
    results = []
    
    start_time_all = time.time()
    
    for test in TEST_CASES:
        print(f"Running Test: {test['id']} - {test['description']}")
        
        start_time = time.time()
        try:
            final_state = app.invoke({"messages": [HumanMessage(content=test['input'])]})
            latency = time.time() - start_time
            messages = final_state["messages"]
            last_message = messages[-1]
            tool_calls_found = []
            for msg in messages:
                if isinstance(msg, AIMessage) and msg.tool_calls:
                    for tc in msg.tool_calls:
                        tool_calls_found.append(tc["name"])
            
            success = False
            
            if test.get("expected_tool"):
                if test["expected_tool"] in tool_calls_found:
                    success = True
                else:
                    success = False
                    print(f"  FAILED: Expected tool '{test['expected_tool']}', found {tool_calls_found}")
                    results.append({"id": test["id"], "success": False, "latency": latency, "error": f"Expected tool '{test['expected_tool']}', found {tool_calls_found}"})
                    continue
            elif test.get("expected_content"):
                content = last_message.content
                if test["expected_content"] in content:
                    success = True
                else:
                    success = False
                    print(f"  FAILED: Expected content '{test['expected_content']}', got '{content}'")
                    results.append({"id": test["id"], "success": False, "latency": latency, "error": f"Expected content '{test['expected_content']}', got '{content}'"})
                    continue
            else:
                success = True
                
            results.append({
                "id": test["id"],
                "success": success,
                "latency": latency
            })
            
        except Exception as e:
            print(f"  ERROR: {e}")
            results.append({
                "id": test["id"],
                "success": False,
                "latency": time.time() - start_time,
                "error": str(e)
            })
            
    total_time = time.time() - start_time_all
    total_tests = len(results)
    passed_tests = sum(1 for r in results if r["success"])
    success_rate = (passed_tests / total_tests) * 100
    avg_latency = sum(r["latency"] for r in results) / total_tests
    
    report_lines = []
    report_lines.append("="*30)
    report_lines.append("DETAILED RESULTS")
    report_lines.append("="*30)
    for r in results:
        status = "PASS" if r["success"] else "FAIL"
        line = f"[{status}] {r['id']} ({r['latency']:.2f}s)"
        if not r["success"] and "error" in r:
            line += f" -> {r['error']}"
        report_lines.append(line)
        
    report_lines.append("\n" + "="*30)
    report_lines.append("="*30)
    report_lines.append("EVALUATION REPORT")
    report_lines.append("="*30)
    report_lines.append(f"Total Tests: {total_tests}")
    report_lines.append(f"Passed:      {passed_tests}")
    report_lines.append(f"Failed:      {total_tests - passed_tests}")
    report_lines.append(f"Success Rate: {success_rate:.2f}%")
    report_lines.append(f"Avg Latency:  {avg_latency:.4f}s")
    report_lines.append("="*30)
    
    report_text = "\n".join(report_lines)
    print(report_text)
    
    with open("evaluation_report.txt", "w", encoding="utf-8") as f:
        f.write(report_text)

if __name__ == "__main__":
    run_evaluation()
