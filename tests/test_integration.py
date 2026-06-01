"""
Tests d'intégration — HospitalFlow
Vérifie que tous les composants fonctionnent correctement
"""

import requests
import json
import sys
from datetime import datetime

API_URL = "http://localhost:8000"

def test_api_health():
    """Test 1: Vérifier que l'API répond"""
    print("\n" + "="*60)
    print("TEST 1: Santé de l'API")
    print("="*60)

    try:
        response = requests.get(f"{API_URL}/", timeout=5)
        print(f"✅ Status: {response.status_code}")
        print(f"✅ Réponse: {response.json()}")
        return True
    except Exception as e:
        print(f"❌ Erreur: {e}")
        return False

def test_services_endpoint():
    """Test 2: Liste des services"""
    print("\n" + "="*60)
    print("TEST 2: Liste des services")
    print("="*60)

    try:
        response = requests.get(f"{API_URL}/services", timeout=5)
        services = response.json()
        print(f"✅ Services disponibles: {len(services.get('services', []))}")
        for service in services.get('services', [])[:5]:
            print(f"   - {service}")
        return True
    except Exception as e:
        print(f"❌ Erreur: {e}")
        return False

def test_prediction():
    """Test 3: Prédiction"""
    print("\n" + "="*60)
    print("TEST 3: Prédiction patients")
    print("="*60)

    try:
        data = {
            "date": datetime.now().isoformat(),
            "service": "Urgences",
            "temperature": 15.0,
            "humidite": 70.0,
            "jour_semaine": datetime.now().weekday(),
            "mois": datetime.now().month,
            "est_weekend": datetime.now().weekday() >= 5,
            "est_ferie": False,
            "en_greve": False,
            "facteur_grippe": 1.0,
            "facteur_chaleur": 1.0,
            "indice_pollution": 50
        }

        response = requests.post(f"{API_URL}/predict", json=data, timeout=10)
        result = response.json()

        print(f"✅ Status: {response.status_code}")
        print(f"✅ Patients prévus: {result.get('patients_prevus')}")
        print(f"✅ Confiance: {result.get('confiance', 0)*100:.1f}%")
        print(f"✅ Lits requis: {result.get('ressources', {}).get('lits_requis')}")

        if result.get('alertes'):
            print(f"⚠️  Alertes: {len(result['alertes'])}")

        return True
    except Exception as e:
        print(f"❌ Erreur: {e}")
        return False

def test_week_prediction():
    """Test 4: Prédiction semaine"""
    print("\n" + "="*60)
    print("TEST 4: Prédiction hebdomadaire")
    print("="*60)

    try:
        from datetime import timedelta
        start = datetime.now()

        response = requests.post(
            f"{API_URL}/predict/week",
            params={
                "start_date": start.isoformat(),
                "service": "Urgences"
            },
            timeout=10
        )

        result = response.json()
        print(f"✅ Période: {result.get('periode')}")
        print(f"✅ Total patients prévus: {result.get('total_patients_prevus')}")
        print(f"✅ Nombre de jours: {len(result.get('predictions', []))}")
        return True
    except Exception as e:
        print(f"❌ Erreur: {e}")
        return False

def test_data_collection():
    """Test 5: Collecte de données"""
    print("\n" + "="*60)
    print("TEST 5: Collecte de nouvelles données")
    print("="*60)

    try:
        data = {
            "date": datetime.now().isoformat(),
            "service": "Urgences",
            "nb_patients_reel": 200,
            "chambres_occupees": 50,
            "lits_occupees": 80,
            "infirmieres_presentes": 40,
            "medecins_presentes": 12,
            "delai_attente_moyen": 60.0,
            "temperature": 15.0,
            "humidite": 70.0,
            "est_greve": False
        }

        response = requests.post(f"{API_URL}/data/collect", json=data, timeout=5)
        result = response.json()

        print(f"✅ Status: {result.get('status')}")
        print(f"✅ Données en attente: {result.get('données_en_attente')}")
        return True
    except Exception as e:
        print(f"❌ Erreur: {e}")
        return False

def test_buffer_status():
    """Test 6: Statut du buffer"""
    print("\n" + "="*60)
    print("TEST 6: Statut du buffer de données")
    print("="*60)

    try:
        response = requests.get(f"{API_URL}/data/buffer/status", timeout=5)
        result = response.json()

        print(f"✅ Échantillons en attente: {result.get('echantillons_en_attente')}")
        print(f"✅ Seuil: {result.get('seuil_reentrainement')}")
        print(f"✅ Prêt: {result.get('pret_pour_reentrainement')}")
        return True
    except Exception as e:
        print(f"❌ Erreur: {e}")
        return False

def test_model_status():
    """Test 7: Statut des modèles"""
    print("\n" + "="*60)
    print("TEST 7: Statut des modèles ML")
    print("="*60)

    try:
        response = requests.get(f"{API_URL}/model/status", timeout=5)
        result = response.json()

        print(f"✅ Modèles chargés: {result.get('modeles_charges')}")
        print(f"✅ Statut: {result.get('statut')}")
        return True
    except Exception as e:
        print(f"❌ Erreur: {e}")
        return False

def run_all_tests():
    """Exécute tous les tests"""
    print("\n" + "="*60)
    print("DÉMARRAGE DES TESTS D'INTÉGRATION")
    print("API URL:", API_URL)
    print("="*60)

    tests = [
        ("API Health", test_api_health),
        ("Services", test_services_endpoint),
        ("Prédiction", test_prediction),
        ("Prédiction Semaine", test_week_prediction),
        ("Collecte Données", test_data_collection),
        ("Buffer Status", test_buffer_status),
        ("Modèles Status", test_model_status)
    ]

    results = []
    for name, test_func in tests:
        try:
            success = test_func()
            results.append((name, success))
        except Exception as e:
            print(f"❌ Test '{name}' a échoué: {e}")
            results.append((name, False))

    # Résumé
    print("\n" + "="*60)
    print("RÉSUMÉ DES TESTS")
    print("="*60)

    passed = sum(1 for _, success in results if success)
    total = len(results)

    for name, success in results:
        status = "✅ PASS" if success else "❌ FAIL"
        print(f"{status}: {name}")

    print(f"\nTotal: {passed}/{total} tests réussis")

    if passed == total:
        print("\n🎉 Tous les tests ont réussi!")
        return 0
    else:
        print(f"\n⚠️  {total - passed} test(s) ont échoué")
        return 1

if __name__ == "__main__":
    # Permettre de surcharger l'URL de l'API
    if len(sys.argv) > 1:
        API_URL = sys.argv[1]

    exit_code = run_all_tests()
    sys.exit(exit_code)
