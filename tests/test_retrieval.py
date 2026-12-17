
from src.rag.retriever import search_knowledge


def test_retrieval_returns_results():

    results = search_knowledge(
        "Purchase order approval",
        top_k=4
    )

    assert len(results) > 0


def test_retrieval_respects_top_k():

    results = search_knowledge(
        "Inventory safety stock",
        top_k=2
    )

    assert len(results) <= 2


def test_retrieval_metadata():

    results = search_knowledge(
        "Supplier delivery lead time",
        top_k=4
    )

    assert results

    for result in results:

        assert "content" in result
        assert "source" in result
        assert "chunk_id" in result
        assert "distance" in result

        assert result["content"].strip()


def test_procurement_policy_retrieval():

    results = search_knowledge(
        "Who must approve a purchase order "
        "exceeding BRL 10,000?",
        top_k=4
    )

    assert any(
        item["source"] == "procurement_policy.txt"
        and "10,000" in item["content"]
        and "procurement manager" in item["content"].lower()
        for item in results
    )


def test_supplier_contract_retrieval():

    results = search_knowledge(
        "What is the standard supplier lead time?",
        top_k=4
    )

    assert any(
        item["source"] == "supplier_contract.txt"
        and "14 calendar days" in item["content"]
        for item in results
    )


def test_inventory_policy_retrieval():

    results = search_knowledge(
        "Minimum safety stock for Health and Beauty",
        top_k=4
    )

    assert any(
        item["source"] == "inventory_policy.txt"
        and "100 units" in item["content"]
        for item in results
    )
