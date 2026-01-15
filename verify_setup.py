import sys
import os

sys.path.append(os.path.join(os.getcwd(), "src"))

print("1. Checking Imports...")
try:
    from src.tools import get_order_details, issue_refund
    from src.rag import retrieve_policy, initialize_knowledge_base
    from src.agent import app
    print("✅ Imports successful.")
except ImportError as e:
    print(f"❌ Import failed: {e}")
    sys.path.append(os.getcwd())
    try:
        from src.tools import get_order_details, issue_refund
        from src.rag import retrieve_policy, initialize_knowledge_base
        from src.agent import app
        print("✅ Imports successful (after path fix).")
    except ImportError as e:
        print(f"❌ Import failed again: {e}")
        sys.exit(1)

print("\n2. Verifying Qdrant & RAG...")
try:
    results = retrieve_policy("refund late delivery")
    if results and len(results) > 10:
        print("✅ RAG Retrieval successful.")
    else:
        print("⚠️ RAG returned empty or short result. Check Qdrant.")
except Exception as e:
    print(f"❌ RAG Error: {e}")
    print("Ensure Qdrant is running at localhost:6333")

print("\n3. Verifying Agent Logic...")
try:
    inputs = {"messages": [("user", "Where is my order ORD-123?")]}
    result = app.invoke(inputs)
    last_msg = result["messages"][-1]
    if last_msg.content or last_msg.tool_calls:
        print("✅ Agent invoked successfully.")
    else:
        print("⚠️ Agent returned empty response.")
except Exception as e:
    print(f"❌ Agent Error: {e}")

print("\n✅ Setup Verification Complete.")
